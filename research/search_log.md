# CryptoJEPA Literature Search Log

**Audit date/time (Asia/Shanghai):** 2026-12-15T16:44:23+08:00  
**Search window covered:** through 2026-12-15 (classic foundations from 2016 onward; JEPA literature from 2022 onward; emphasis on 2025-2026 concurrent work)  
**Auditor:** literature & novelty auditor (independent of the CryptoJEPA implementation)  
**Raw query log:** [`search_log.jsonl`](search_log.jsonl) (one JSON object per query; this Markdown is a human-readable rendering).  
**Reproducibility scripts (outside repo):** `D:\DSH\JEPA\.work\lit\*` (arXiv, OpenAlex, ePrint, OpenReview, GitHub collectors; PDF/text extraction; metadata verification).

> Timestamps in the raw JSONL are ISO-8601 with +08:00. API query timestamps were recorded by the scripts. `web_search` batches were executed interactively and logged post hoc; their timestamps are approximate to the minute and marked `time_note`. `web_search` returns a merged top-10 source list per batch, so `n_results = 10` means "10 displayed sources", not total matches. The brief's 30 strings were run verbatim on OpenAlex and web_search, and each was mapped to an explicit Boolean query on arXiv; all 30 × 3 = 90 coverage runs are confirmed in the table below. Other sources were queried with targeted equivalents, as documented.

## 1. Sources queried, endpoints, and access status

| Source | Endpoint / URL | Access status | Queries logged |
|---|---|---|---|
| arXiv | `https://export.arxiv.org/api/query` | Full API access | 63 |
| OpenAlex (title/abstract + fulltext) | `https://api.openalex.org/works` | Accessible; intermittent 429 late in session | 41 title/abstract + 12 fulltext |
| IACR ePrint | `https://eprint.iacr.org/search?q=...` | Full search access | 22 |
| OpenReview API2 | `https://api2.openreview.net/notes/search` (`source=forum`) | Search accessible; direct venue/invitation endpoints returned 403; occasional 429 | 19 |
| GitHub | `https://api.github.com/search/repositories`; repository contents API | Repository search accessible; unauthenticated code search unavailable | 12 repo searches + several repository inspections |
| web_search tool | Harness web search (merged top-10 sources per batch) | Accessible | 21 batches / 149 query entries |
| Google Scholar | `https://scholar.google.com/` | **Blocked** (`web_fetch` failed; browser/JS challenge) | 1 failed probe |
| Semantic Scholar Graph API | `https://api.semanticscholar.org/graph/v1/` | **Blocked** (persistent HTTP 429 on repeated attempts with backoff) | 2 probes (search, bulk) |
| DBLP API | `https://dblp.org/search/publ/api` (+ mirrors) | **Blocked** by Anubis anti-bot challenge (HTTP 202); DBLP records reached only via web-search snippets | 1 probe; 3 mirrors tested |
| Crossref API | `https://api.crossref.org/works` | Initial probes worked; metadata verification batch hit persistent HTTP 429 | 1 batch attempt (30 titles) |
| ACM / IEEE / USENIX / Springer / ACL / CVF / OpenReview pages | Publisher and proceedings pages | Used for verification where accessible; some publisher pages (ScienceDirect, ACM) blocked by bot checks, so abstracts/DOIs were cross-checked via OpenAlex/Crossref/ACL/CVF/ePrint/publisher records | — |

### Access notes and substitutions

**Venue coverage.** ML venues were covered via OpenReview (`term=JEPA` forum sweep across ICLR 2026, NeurIPS 2026, ICML 2026, CVPR 2026, ECCV 2026 and ICLR 2027 submissions, plus homomorphic/encrypted single-term sweeps), OpenAlex, arXiv, and web_search; CVPR/ECCV/AAAI were checked through OpenAlex/web_search/arXiv rather than dedicated conference sites. Systems/security venues (IEEE S&P, EuroS&P, USENIX Security, NDSS, ACM CCS, ACL, CSCWD, WAHC, Springer LNCS/ICICS etc.) were covered via IACR ePrint, DOI/publisher records, OpenAlex, and targeted web_search. No dedicated IEEE Xplore, ACM Digital Library, USENIX, or Springer search APIs were used (publisher pages were often bot-blocked); coverage was through indexing/metadata records and targeted web queries. This is a limitation recorded in `novelty_audit.md` §9.

- **Google Scholar** could not be queried. Substituted with OpenAlex (title/abstract + fulltext), arXiv, OpenReview, ePrint, web_search, and publisher/proceedings pages.
- **Semantic Scholar API** returned HTTP 429 on every attempt. Substituted with OpenAlex, arXiv, Crossref, ePrint, and web_search. Semantic Scholar web pages surfaced only incidentally through web search.
- **DBLP API** was blocked by the Anubis proof-of-work challenge on `dblp.org`, `dblp.uni-trier.de`, and `dblp.dagstuhl.de`. DBLP records were used only when surfaced by web_search (e.g., NEXUS/NDSS and ERNN-MPC/ACC records); core metadata was independently verified through arXiv, ePrint, OpenAlex, DOI/publisher pages, ACL Anthology, CVF, and proceedings pages.
- **Crossref** returned HTTP 429 for the batch verification script. Verification was performed using OpenAlex, arXiv, ePrint, ACL/CVF/proceedings, publisher/DOI records, and direct ePrint pages instead.
- **OpenReview** direct `/notes?invitation=...` requests returned HTTP 403; `/notes/search?term=...&source=forum` worked. Because search is OR-like for multi-term queries, broad single-term sweeps (`homomorphic`, `encrypted`, `"fully homomorphic"`, `"homomorphic encryption"`) were run and filtered locally by venue/title/abstract, while exact quoted phrases were checked individually (mostly count 0).
- **GitHub code search** requires authentication and was not used. Repository search (name/description) plus web_search `site:github.com` was used. This means a private or unindexed FHE-JEPA code repository could be missed; see threats to validity in `novelty_audit.md`.
- No credentials were used or committed; no attempt was made to access paywalled content improperly. Full texts were read where legally accessible (arXiv/ePrint/NSF PAR/author PDFs/OpenReview/ACL/CVF).

## 2. Brief exact queries — coverage confirmation

All 30 exact strings from the project brief were run verbatim on OpenAlex (title/abstract search) and web_search, and each was mapped to an explicit Boolean query on arXiv. `web_search` count is displayed sources (10 per batch), not total matches. arXiv `n` is the number of returned entries for the structured Boolean equivalent of the labelled brief query; OpenAlex `n` is `title_and_abstract.search` count.


| # | Brief query string | arXiv n | OpenAlex n | web_search n | Confirmed |
|---|---|---|---|---|---|
| 1 | JEPA homomorphic encryption | 0 | 0 | 10 | run, run, run |
| 2 | JEPA fully homomorphic encryption | 0 | 0 | 10 | run, run, run |
| 3 | encrypted JEPA inference | 0 | 0 | 10 | run, run, run |
| 4 | privacy-preserving JEPA | 2 | 8 | 10 | run, run, run |
| 5 | secure JEPA inference | 0 | 0 | 10 | run, run, run |
| 6 | joint embedding predictive architecture cryptography | 2 | 7 | 10 | run, run, run |
| 7 | joint embedding predictive architecture MPC | 3 | 22 | 10 | run, run, run |
| 8 | joint embedding predictive architecture secure inference | 0 | 8 | 10 | run, run, run |
| 9 | encrypted latent prediction | 0 | 177 | 10 | run, run, run |
| 10 | encrypted latent dynamics | 0 | 64 | 10 | run, run, run |
| 11 | homomorphic world model | 4 | 1027 | 10 | run, run, run |
| 12 | privacy-preserving world model | 6 | 8992 | 10 | run, run, run |
| 13 | encrypted world model | 0 | 1878 | 10 | run, run, run |
| 14 | FHE world model | 0 | 126 | 10 | run, run, run |
| 15 | homomorphic model predictive control | 5 | 116 | 10 | run, run, run |
| 16 | encrypted action-conditioned prediction | 0 | 3 | 10 | run, run, run |
| 17 | FHE vision transformer | 1 | 5 | 10 | run, run, run |
| 18 | FHE latent world model | 0 | 19 | 10 | run, run, run |
| 19 | FHE reinforcement learning | 10 | 19 | 10 | run, run, run |
| 20 | privacy-preserving representation learning | 50 | 1888 | 10 | run, run, run |
| 21 | CryptoJEPA | 0 | 0 | 10 | run, run, run |
| 22 | FHE self-supervised learning | 0 | 1 | 10 | run, run, run |
| 23 | encrypted self-supervised vision models | 3 | 10 | 10 | run, run, run |
| 24 | secure inference JEPA | 0 | 0 | 10 | run, run, run |
| 25 | zero-knowledge JEPA | 0 | 18 | 10 | run, run, run |
| 26 | MPC world model | 50 | 2730 | 10 | run, run, run |
| 27 | homomorphic predictive coding | 0 | 32 | 10 | run, run, run |
| 28 | encrypted dynamics model | 5 | 318 | 10 | run, run, run |
| 29 | FHE latent dynamics | 0 | 3 | 10 | run, run, run |
| 30 | privacy-preserving model-based reinforcement learning | 2 | 1196 | 10 | run, run, run |

**arXiv query translation:** because arXiv's API does not treat an arbitrary natural-language string as a full-text phrase query, each brief query was translated to a Boolean query over title/abstract terms (e.g., `all:JEPA AND all:homomorphic AND all:encryption`) and recorded verbatim in the arXiv table below. The exact brief string was used verbatim for OpenAlex (`title_and_abstract.search`) and web_search. For `homomorphic world model`, `FHE world model`, `homomorphic model predictive control`, etc., arXiv Boolean queries include both `all:"fully homomorphic"` and broader `all:homomorphic` variants where relevant; see queries in §3.

## 3. arXiv queries

All queries were sent to `https://export.arxiv.org/api/query` with `max_results=50` (or 100 for recent/variant queries), sorted by relevance, except `R*` recent-listing queries sorted by submittedDate. `n` is the number of returned entries. Exact query strings are shown.


| Time (Asia/Shanghai) | ID | Label | Query | n | Notable returned items (first 8-10) |
|---|---|---|---|---|---|
| 15:57:37 | Q01 | JEPA homomorphic encryption | `all:JEPA AND all:homomorphic AND all:encryption` | 0 |  |
| 15:57:40 | Q02 | JEPA fully homomorphic encryption | `all:JEPA AND all:"fully homomorphic"` | 0 |  |
| 15:57:44 | Q03 | encrypted JEPA inference | `all:encrypted AND all:JEPA AND all:inference` | 0 |  |
| 15:57:48 | Q04 | privacy-preserving JEPA | `all:"privacy-preserving" AND all:JEPA` | 2 | 2607.11064v1 \| WiFi-JEPA: Self-supervised Learning for WiFi-CSI 3D Human Pose Estimation; 2611.32113v1 \| PhysRF-WorldJEPA: Transforming Heterogeneous Large Language Models into Manifold-Decoupled Millimeter-Wave Radar... |
| 15:57:52 | Q05 | secure JEPA inference | `all:"secure inference" AND all:JEPA` | 0 |  |
| 15:57:55 | Q06 | joint embedding predictive architecture cryptography | `all:"joint embedding predictive architecture" AND all:cryptography` | 2 | 2612.14080v2 \| GAIT: Verifying AI Agents' Conduct Against Their Declared Intent with Goal-Conditioned World Models and Anytime-Valid Tests; 2611.00427v1 \| Spoofing the Latent State: Imperceptible Goal-Image Attacks De... |
| 15:57:59 | Q07 | joint embedding predictive architecture MPC | `all:"joint embedding predictive architecture" AND all:MPC` | 3 | 2611.20593v1 \| JEPTERA: A Platform Agnostic JEPA-Assisted Model Predictive Planner for Urban UAV Navigation; 2608.05720v2 \| PhyLatent: Learning Dynamics-Relevant Representations for JEPA World Models; 2612.19092v1 \| A... |
| 15:58:03 | Q08 | joint embedding predictive architecture secure inference | `all:"joint embedding predictive architecture" AND all:"secure inference"` | 0 |  |
| 15:58:07 | Q09 | encrypted latent prediction | `all:encrypted AND all:"latent prediction"` | 0 |  |
| 15:58:10 | Q10 | encrypted latent dynamics | `all:encrypted AND all:"latent dynamics"` | 0 |  |
| 15:58:14 | Q11 | homomorphic world model | `all:homomorphic AND all:"world model"` | 4 | 2603.20048v1 \| Structured Latent Dynamics in Wireless CSI via Homomorphic World Models; 2204.13661v2 \| Toward Compositional Generalization in Object-Oriented World Modeling; 1506.07290v1 \| Scientific Modelling with Co... |
| 15:58:18 | Q12 | privacy-preserving world model | `all:"privacy-preserving" AND all:"world model"` | 6 | 2601.00911v3 \| Device-Native Autonomous Agents for Privacy-Preserving Negotiations; 2608.23248v1 \| Future Querying: Can LLMs Serve as Implicit Medical World Models?; 2611.32113v1 \| PhysRF-WorldJEPA: Transforming Heter... |
| 15:58:22 | Q13 | encrypted world model | `all:encrypted AND all:"world model"` | 0 |  |
| 15:58:25 | Q14 | FHE world model | `all:"fully homomorphic" AND all:"world model"` | 0 |  |
| 15:58:29 | Q15 | homomorphic model predictive control | `all:homomorphic AND all:"model predictive control"` | 5 | 2607.21136v1 \| Safety and Security: Experimental Validation of Encrypted Model Predictive Control; 1803.09891v2 \| Cloud-based MPC with Encrypted Data; 2611.25494v1 \| Koopman Lifting for Linear Encrypted Control of Non... |
| 15:58:33 | Q16 | encrypted action-conditioned prediction | `all:encrypted AND all:"action-conditioned"` | 0 |  |
| 15:58:37 | Q17 | FHE vision transformer | `all:"fully homomorphic" AND all:"vision transformer"` | 1 | 2607.23478v2 \| ATLAS: Automated Approximation of Transformers for Efficient Homomorphic Inference in One Hour |
| 15:58:41 | Q18 | FHE latent world model | `all:"fully homomorphic" AND all:"latent world model"` | 0 |  |
| 15:58:45 | Q19 | FHE reinforcement learning | `all:"fully homomorphic" AND all:"reinforcement learning"` | 10 | 2002.00506v2 \| SARSA(0) Reinforcement Learning over Fully Homomorphic Encryption; 2610.02074v1 \| Homomorphic Advantage Operator: Stabilizing Reinforcement Learning Under Fully Homomorphic Encryption Constraints; 2601.... |
| 15:58:49 | Q20 | privacy-preserving representation learning | `all:"privacy-preserving" AND all:"representation learning"` | 50 | 2510.05535v3 \| Permutation-Invariant Representation Learning for Robust and Privacy-Preserving Feature Selection; 2505.13085v2 \| Universal Semantic Disentangled Privacy-preserving Speech Representation Learning; 2509.... |
| 15:58:53 | Q21 | CryptoJEPA | `all:CryptoJEPA` | 0 |  |
| 15:58:56 | Q22 | FHE self-supervised learning | `all:"fully homomorphic" AND all:"self-supervised"` | 0 |  |
| 15:59:00 | Q23 | encrypted self-supervised vision models | `all:encrypted AND all:"self-supervised" AND all:vision` | 3 | 2301.02064v3 \| Single-round Self-supervised Distributed Learning using Vision Transformer; 2208.14657v1 \| EViT: Privacy-Preserving Image Retrieval via Encrypted Vision Transformer in Cloud Computing; 2301.03045v2 \| Se... |
| 15:59:04 | Q24 | secure inference JEPA | `all:"secure inference" AND all:"joint embedding"` | 0 |  |
| 15:59:08 | Q25 | zero-knowledge JEPA | `all:"zero-knowledge" AND all:JEPA` | 0 |  |
| 15:59:12 | Q26 | MPC world model | `all:MPC AND all:"world model"` | 50 | 2602.01780v4 \| DDP-WM: Disentangled Dynamics Prediction for Efficient World Models; 2606.15594v1 \| Pixels to Proofs: Probabilistically-Safe Latent World Model Control via Parallel Conformal Robust MPC; 2511.03077v1 \| ... |
| 15:59:16 | Q27 | homomorphic predictive coding | `all:homomorphic AND all:"predictive coding"` | 0 |  |
| 15:59:19 | Q28 | encrypted dynamics model | `all:encrypted AND all:"dynamics model"` | 5 | 2310.08418v1 \| Privacy-Preserved Aggregate Thermal Dynamic Model of Buildings; chao-dyn/9806016v1 \| Delayed Dynamics toward Applications; 0906.1111v1 \| Chaos généré par une non linéarité 2D et une dynamique à retard; ... |
| 15:59:23 | Q29 | FHE latent dynamics | `all:"fully homomorphic" AND all:"latent dynamics"` | 0 |  |
| 15:59:27 | Q30 | privacy-preserving model-based reinforcement learning | `all:"privacy-preserving" AND all:"model-based reinforcement learning"` | 2 | 2109.05549v3 \| Federated Ensemble Model-based Reinforcement Learning in Edge Computing; 2506.12358v1 \| Relative Entropy Regularized Reinforcement Learning for Efficient Encrypted Policy Synthesis |
| 15:59:31 | V01 | JEPA encryption/privacy/security variants | `(all:JEPA AND all:encryption) OR (all:JEPA AND all:cryptography) OR (all:JEPA AND all:privacy) OR (all:JEPA AND all:secure)` | 6 | 2409.04081v3 \| UI-JEPA: Towards Active Perception of User Intent through Onscreen User Activity; 2607.11064v1 \| WiFi-JEPA: Self-supervised Learning for WiFi-CSI 3D Human Pose Estimation; 2610.22792v1 \| Prune the Leaky... |
| 15:59:35 | V02 | JEPA federated / secure aggregation | `all:JEPA AND (all:federated OR all:"secure aggregation")` | 1 | 2607.16681v1 \| A Framework for Early Sepsis Prediction via Self-Supervised (JEPA) and Federated Representation Learning |
| 15:59:39 | V03 | JEPA attack/adversarial/backdoor/verification | `all:JEPA AND (all:attack OR all:adversarial OR all:backdoor OR all:verification OR all:"membership inference")` | 18 | 2611.06247v1 \| CAPE-JEPA - Cross-modal Adversarial Probabilistic Embedding JEPA; 2611.30530v1 \| Assembly-JEPA: Using World Models for Fine-Grained Industrial Image Verification; 2611.17905v1 \| Cracks in Embeddings: Ro... |
| 15:59:43 | V04 | fully homomorphic + world/latent/dynamics synonyms | `all:"fully homomorphic" AND (all:"world model" OR all:"latent dynamics" OR all:"latent prediction" OR all:"dynamics model")` | 0 |  |
| 15:59:49 | V05 | FHE/FHE abbreviations + transformer/SSL/world | `(all:FHE OR all:"homomorphic encryption") AND (all:transformer OR all:"self-supervised" OR all:"world model" OR all:JEPA)` | 100 | 2501.07047v4 \| Leveraging ASIC AI Chips for Homomorphic Encryption; 2009.00111v1 \| Homomorphic Encryption for Quantum Annealing with Spin Reversal Transformations; 1611.08769v1 \| Secure Fast Fourier Transform using Fu... |
| 15:59:53 | V06 | encrypted/private + latent prediction/dynamics/world model | `(all:encrypted OR all:private OR all:"privacy-preserving") AND (all:"latent prediction" OR all:"latent dynamics" OR all:"world model")` | 32 | 2601.00911v3 \| Device-Native Autonomous Agents for Privacy-Preserving Negotiations; 2612.21397v1 \| PWM: Supply--Demand-Informed Conditional Koopman World Model for Probabilistic Electricity Forecasting; 2611.07403v1 \|... |
| 15:59:58 | V07 | secure/private model predictive control with encryption | `(all:encrypted OR all:"privacy-preserving") AND all:"model predictive control"` | 17 | 2603.19450v1 \| Variational Encrypted Model Predictive Control; 2112.10625v2 \| Privacy-Preserving Nonlinear Cloud-based Model Predictive Control via Affine Masking; 2607.21136v1 \| Safety and Security: Experimental Vali... |
| 16:00:02 | V08 | JEPA privacy/security full phrase variants | `("joint-embedding predictive architecture" OR "joint embedding predictive architecture") AND (encryption OR cryptographic OR privacy OR secure OR homomorphic)` | 3 | 2603.20048v1 \| Structured Latent Dynamics in Wireless CSI via Homomorphic World Models; 2610.22792v1 \| Prune the Leaky Neurons: Mitigating Private Data Leakage in Fine-Tuned LLMs via Joint-Embedding-Guided Pruning; 26... |
| 16:00:15 | R01 | recent 2025-2026 FHE/secure inference + transformer/SSL/world model (cs.CR) | `cat:cs.CR AND (all:FHE OR all:"fully homomorphic" OR all:"homomorphic encryption") AND (all:transformer OR all:"self-supervised" OR all:"world model" OR all:JEPA OR all:"latent prediction") AND submittedDate:[202501010000 TO 202612312359]` | 74 | 2612.11328v2 \| Chameleon: Compute in HE, Re-encode via MPC for Private Transformer Inference; 2611.29353v2 \| NPUFHE: An Efficient CKKS Execution System for Ascend NPUs; 2611.27175v1 \| Felid: A Flexible and Efficient D... |
| 16:00:22 | R02 | recent 2025-2026 FHE/secure inference + transformer/SSL/world model (cs.LG) | `cat:cs.LG AND (all:FHE OR all:"fully homomorphic" OR all:"homomorphic encryption") AND (all:transformer OR all:"self-supervised" OR all:"world model" OR all:JEPA OR all:"latent prediction") AND submittedDate:[202501010000 TO 202612312359]` | 17 | 2611.01450v1 \| CipherFlow: Compiling AI Programs for Efficient Cryptographically Secure Inference; 2610.33224v1 \| Holo-NN: Holographic Nearest Neighbor Search via Compressive Sensing; 2609.35352v2 \| Fiona: Acceleratin... |
| 16:00:29 | R03 | recent 2025-2026 encrypted/private JEPA/world/latent (cs.CR) | `cat:cs.CR AND (all:JEPA OR all:"world model" OR all:"latent prediction" OR all:"latent dynamics") AND (all:encrypted OR all:"privacy-preserving" OR all:homomorphic OR all:"secure inference" OR all:MPC OR all:"zero-knowledge") AND submittedDate:[202501010000 TO 202612312359]` | 4 | 2609.15781v1 \| When the World Lies: Backdoor Attacks on Latent World Models for Downstream Control; 2606.22966v1 \| Attacking the Trusted Imagination: Oracle-Level Integrity Attacks on Imagine-then-Act World Models; 26... |
| 16:00:40 | R04 | recent 2025-2026 encrypted/private JEPA/world/latent (cs.LG) | `cat:cs.LG AND (all:JEPA OR all:"world model" OR all:"latent prediction" OR all:"latent dynamics") AND (all:encrypted OR all:"privacy-preserving" OR all:"secure inference" OR all:MPC OR all:"zero-knowledge") AND submittedDate:[202501010000 TO 202612312359]` | 37 | 2612.21472v1 \| Physics-Aware World Model and Grouped MPPI Control for Product Firing Quality in a Roller Kiln Physics Twin; 2611.34597v1 \| $μ$MPC: Microsecond-Scale Nonlinear and World Model Control from Edge to GPU v... |
| 16:00:53 | R05 | JEPA + crypto terms recent 2025-2026 all categories | `all:JEPA AND (all:encryption OR all:homomorphic OR all:cryptographic OR all:"secure inference" OR all:MPC OR all:"zero-knowledge" OR all:privacy) AND submittedDate:[202501010000 TO 202612312359]` | 16 | 2611.32113v1 \| PhysRF-WorldJEPA: Transforming Heterogeneous Large Language Models into Manifold-Decoupled Millimeter-Wave Radar World Models; 2611.27124v1 \| A Plan or an Adversarial Example? A Round-Trip Check for Lat... |
| 16:02:42 | S01 | JEPA and FHE/CKKS/TFHE/OpenFHE/SEAL | `all:JEPA AND (all:CKKS OR all:TFHE OR all:OpenFHE OR all:SEAL OR all:"homomorphic encryption")` | 3 | 2610.23968v2 \| IMPULSE: Push First, Then Predict in V-JEPA 2 Feature Space; 2611.05577v1 \| Readable Is Not Steerable: Pre-Registered Tests of Physical Structure in Learned Fluid Representations; 2611.41319v2 \| Masking... |
| 16:02:46 | S02 | world model and FHE/CKKS/TFHE/OpenFHE | `all:"world model" AND (all:CKKS OR all:TFHE OR all:OpenFHE OR all:"homomorphic encryption" OR all:"fully homomorphic")` | 0 |  |
| 16:02:50 | S03 | latent world model + encrypted/privacy/homomorphic/secure | `all:"latent world model" AND (all:encrypted OR all:privacy OR all:homomorphic OR all:secure)` | 3 | 2612.14630v1 \| Conditioning on Control: A Latent World Model for Cross-Plant Anomaly Detection; 2606.01520v1 \| TERRA: Task-Embedded Reasoning and Representation Architecture for Cross-Domain Applications; 2606.16274v1... |
| 16:02:54 | S04 | action-conditioned + encrypted/homomorphic/privacy | `all:"action-conditioned" AND (all:encrypted OR all:homomorphic OR all:privacy)` | 6 | 2603.20048v1 \| Structured Latent Dynamics in Wireless CSI via Homomorphic World Models; 2612.08468v1 \| Privacy-Preserving Video Understanding with Small Vision-Language Models; 2606.01520v1 \| TERRA: Task-Embedded Reas... |
| 16:02:58 | S05 | self-supervised + CKKS/TFHE/homomorphic encryption | `all:"self-supervised" AND (all:CKKS OR all:TFHE OR all:"homomorphic encryption" OR all:"fully homomorphic")` | 1 | 2509.25205v1 \| Polynomial Contrastive Learning for Privacy-Preserving Representation Learning on Graphs |
| 16:03:02 | S06 | vision transformer + world model + encrypted/privacy | `all:"vision transformer" AND all:"world model" AND (all:encrypted OR all:homomorphic OR all:privacy)` | 0 |  |
| 16:03:06 | S07 | V-JEPA + privacy/encryption/security/attack | `all:"V-JEPA" AND (all:privacy OR all:encrypted OR all:secure OR all:attack OR all:adversarial)` | 1 | 2605.13904v1 \| Feature Visualization Recovers Known Cortical Selectivity from TRIBE v2 |
| 16:03:10 | S08 | LeWorldModel + privacy/encryption/security/attack | `all:"LeWorldModel" AND (all:privacy OR all:encrypted OR all:secure OR all:attack OR all:adversarial)` | 1 | 2611.00427v1 \| Spoofing the Latent State: Imperceptible Goal-Image Attacks Derail Planning in LeWorldModel |
| 16:03:14 | S09 | embedding prediction + encrypted/homomorphic | `all:"embedding prediction" AND (all:encrypted OR all:homomorphic)` | 2 | 2603.20048v1 \| Structured Latent Dynamics in Wireless CSI via Homomorphic World Models; 2606.01520v1 \| TERRA: Task-Embedded Reasoning and Representation Architecture for Cross-Domain Applications |
| 16:03:19 | S10 | world model + secure inference | `all:"world model" AND all:"secure inference"` | 0 |  |
| 16:03:23 | S11 | encrypted/private representation learning in vision | `all:(encrypted OR private) AND all:"representation learning" AND all:vision` | 43 | 2403.02506v2 \| Differentially Private Representation Learning via Image Captioning; 2201.11613v2 \| Domain-Invariant Representation Learning from EEG with Private Encoders; 2010.01792v5 \| Can we Generalize and Distribu... |
| 16:03:27 | S12 | private inference + world model/JEPA/self-supervised | `all:"private inference" AND (all:"world model" OR all:JEPA OR all:"self-supervised")` | 0 |  |
| 16:03:30 | S13 | encrypted latent representation / homomorphic latent representation | `(all:encrypted OR all:homomorphic) AND all:"latent representation"` | 7 | 2506.15258v2 \| Privacy-Preserving Chest X-ray Classification in Latent Space with Homomorphically Encrypted Neural Inference; 2608.20428v1 \| Approximate Homomorphisms and Convergent Representations in Transducers; 250... |
| 16:03:35 | S14 | confidential/secure world models | `(all:confidential OR all:secure) AND all:"world model"` | 45 | 2510.07092v1 \| Generative World Modelling for Humanoids: 1X World Model Challenge Technical Report; 2411.17027v1 \| D$^2$-World: An Efficient World Model through Decoupled Dynamic Flow; 2607.23147v2 \| False Prophets: O... |
| 16:03:40 | S15 | self-supervised learning + homomorphic/encrypted | `all:"self-supervised learning" AND (all:homomorphic OR all:encrypted)` | 7 | 2211.08282v1 \| Homomorphic Self-Supervised Learning; 2509.23522v1 \| Network Traffic Classification Using Self-Supervised Learning and Confident Learning; 2505.21462v1 \| M3S-UPD: Efficient Multi-Stage Self-Supervised L... |
| 16:03:47 | S16 | recent 2025-2026 FHE + JEPA/SSL/world model (all categories) | `(all:"fully homomorphic" OR all:JEPA) AND (all:JEPA OR all:"self-supervised" OR all:"world model") AND submittedDate:[202501010000 TO 202612312359]` | 100 | 2610.00727v1 \| CF-JEPA: Improving Robustness of JEPA World Models via Controllability Factorization; 2605.25313v1 \| UWM-JEPA: Predictive World Models That Imagine in Belief Space; 2605.09241v1 \| Sub-JEPA: Subspace Gau... |
| 16:03:52 | S17 | recent 2025-2026 privacy-preserving JEPA/world/latent dynamics | `(all:"privacy-preserving" OR all:encrypted) AND (all:JEPA OR all:"world model" OR all:"latent dynamics" OR all:"latent prediction") AND submittedDate:[202501010000 TO 202612312359]` | 7 | 2601.00911v3 \| Device-Native Autonomous Agents for Privacy-Preserving Negotiations; 2607.11064v1 \| WiFi-JEPA: Self-supervised Learning for WiFi-CSI 3D Human Pose Estimation; 2608.23248v1 \| Future Querying: Can LLMs Se... |
| 16:03:56 | S18 | JEPA + homomorphic/encrypted fulltext-like broad | `all:JEPA AND (all:homomorphic OR all:encrypted OR all:encryption OR all:CKKS OR all:FHE)` | 1 | 2603.20048v1 \| Structured Latent Dynamics in Wireless CSI via Homomorphic World Models |
| 16:04:01 | S19 | “joint embedding predictive architecture” + privacy/secure/cryptography (all categories) | `("joint-embedding predictive architecture" OR "joint embedding predictive architecture") AND (privacy OR secure OR cryptographic OR encryption OR encrypted OR homomorphic)` | 3 | 2603.20048v1 \| Structured Latent Dynamics in Wireless CSI via Homomorphic World Models; 2610.22792v1 \| Prune the Leaky Neurons: Mitigating Private Data Leakage in Fine-Tuned LLMs via Joint-Embedding-Guided Pruning; 26... |
| 16:04:04 | S20 | world model + homomorphic encryption in title/abstract | `all:"world model" AND all:"homomorphic encryption"` | 0 |  |

## 4. OpenAlex queries

### 4.1 Title/abstract sweep (brief queries + variants)

Endpoint: `https://api.openalex.org/works?filter=title_and_abstract.search:<query>&per-page=10&select=...`  
`n` is the OpenAlex `meta.count`; `cost_usd` is OpenAlex's reported per-query cost (0.001). The 30 exact brief strings are O01-O30; variants are O31-O40.


| Time | ID | Query | n | Top returned items (first 4-8) |
|---|---|---|---|---|
| 16:08:18 | O01 | `JEPA homomorphic encryption` | 0 |  |
| 16:08:20 | O02 | `JEPA fully homomorphic encryption` | 0 |  |
| 16:08:21 | O03 | `encrypted JEPA inference` | 0 |  |
| 16:08:25 | O04 | `privacy-preserving JEPA` | 8 | 2026 \| WiFi-JEPA: Self-supervised Learning for WiFi-CSI 3D Human Pose Estimation; 2026 \| Human-Centric Zero Trust Identity Architecture for the Fifth Industrial Revolution: A JEPA-Driven Approach t... |
| 16:08:27 | O05 | `secure JEPA inference` | 0 |  |
| 16:08:30 | O06 | `joint embedding predictive architecture cryptography` | 7 | 2026 \| Lar Framework: Deterministic Metacognition and Joint-Embedding Predictive Architecture (JEPA) Integration; 2026 \| PerpSys: A Ternary (3-State) Metabolizing Joint Embedding Predictive Archite... |
| 16:08:33 | O07 | `joint embedding predictive architecture MPC` | 22 | 2026 \| Spatially-Aware Joint Embedding Predictive Architectures for Closed-Loop Autonomous Navigation in Decoder-Free Voxel World Models; 2025 \| DEQ-MPC : Deep Equilibrium Model Predictive Control;... |
| 16:08:37 | O08 | `joint embedding predictive architecture secure inference` | 8 | 2026 \| The Architecture of Erasure: A Forensic Audit of the CollectiveOS Expropriation and the Sovereign Isomorphism; 2026 \| RepTC: Representation-Aware Optimization for Efficient Traffic Classific... |
| 16:08:40 | O09 | `encrypted latent prediction` | 177 | 2026 \| Tail-Latency-Safe Privacy for Predictive Autoscaling via a Lightweight Encrypted Prediction Head; 2017 \| Encrypted prediction: A hacker's perspective; 2026 \| SecReasoner: Latent Security Rea... |
| 16:08:42 | O10 | `encrypted latent dynamics` | 64 | 2026 \| HALO: Revealing the inadequacy of backdoor defenses in encrypted traffic classification; 2023 \| Photonic Reservior Computing or Real-Time Malware Detection in Encrypted Network Traffic; 2026... |
| 16:08:44 | O11 | `homomorphic world model` | 1027 | 2026 \| Structured Latent Dynamics in Wireless CSI via Homomorphic World Models; 2024 \| Analyzing Machine Learning Models for Activity Recognition Using Homomorphically Encrypted Real-World Smart Ho... |
| 16:08:46 | O12 | `privacy-preserving world model` | 8992 | 2026 \| FedCataract-Sentinel: Privacy-Preserving World-Model-Orchestrated Framework for Automatic Cataract Recognition and Adversarial Anomaly Threa; 2006 \| The Applicability of the Perturbation Mod... |
| 16:08:48 | O13 | `encrypted world model` | 1878 | 2024 \| Analyzing Machine Learning Models for Activity Recognition Using Homomorphically Encrypted Real-World Smart Home Datasets: A Case Study; 2002 \| Executing SQL over encrypted data in the datab... |
| 16:08:51 | O14 | `FHE world model` | 126 | 2025 \| Testing and Understanding Deviation Behaviors in FHE-Hardened Machine Learning Models; 2025 \| High-Throughput Universally Composable Threshold FHE Decryption; 2026 \| Fission: A Unified FHE A... |
| 16:08:53 | O15 | `homomorphic model predictive control` | 116 | 2026 \| Homomorphically encrypted neural network modeling and predictive control for data-privacy-preserving control systems; 2026 \| Privacy-Preserving Distributed Modeling and Predictive Control Us... |
| 16:08:55 | O16 | `encrypted action-conditioned prediction` | 3 | 2026 \| The Temporal Governance Architecture: A Reference Model for Autonomous Multi Agent Systems; 2024 \| Exploring the Exciting Possibilities of Visual ChatGPT in Pressure Injury Care: Time for Ch... |
| 16:08:57 | O17 | `FHE vision transformer` | 5 | 2026 \| ATLAS: Automated Approximation of Transformers for Efficient Homomorphic Inference in One Hour; 2025 \| An Automated Diabetic Retinopathy Severity Level Classification using Vertically Stacke... |
| 16:08:59 | O18 | `FHE latent world model` | 19 | 2025 \| High-Throughput Universally Composable Threshold FHE Decryption; 2026 \| Fission: A Unified FHE Accelerator Supporting Variable Bit-Widths; 2026 \| HE-DeepFM: An FHE Inference System for CTR P... |
| 16:09:00 | O19 | `FHE reinforcement learning` | 19 | 2021 \| SARSA(0) Reinforcement Learning over Fully Homomorphic Encryption; 2025 \| Efficient Implementation of Reinforcement Learning over Homomorphic Encryption; 2020 \| Privacy-Preserving Reinforcem... |
| 16:09:03 | O20 | `privacy-preserving representation learning` | 1888 | 2021 \| Privacy-Preserving Representation Learning on Graphs: A Mutual Information Perspective; 2019 \| Privacy-preserving Representation Learning by Disentanglement; 2023 \| Privacy-preserving Repres... |
| 16:09:05 | O21 | `CryptoJEPA` | 0 |  |
| 16:09:06 | O22 | `FHE self-supervised learning` | 1 | 2024 \| Privacy Preserving Genomic Data Imputation using Autoencoders |
| 16:09:09 | O23 | `encrypted self-supervised vision models` | 10 | 2026 \| LitCVit: A Lightweight Self-Supervised Contrastive Vision Transformer for Encrypted Malicious Traffic Detection; 2024 \| EViT: Privacy-Preserving Image Retrieval via Encrypted Vision Transfor... |
| 16:09:11 | O24 | `secure inference JEPA` | 0 |  |
| 16:09:13 | O25 | `zero-knowledge JEPA` | 18 | 2026 \| Knowledge, Rules and Their Embeddings: Two Paths towards Neuro-Symbolic JEPA; 2026 \| Human-Centric Zero Trust Identity Architecture for the Fifth Industrial Revolution: A JEPA-Driven Approac... |
| 16:09:15 | O26 | `MPC world model` | 2730 | 2025 \| DR-MPC: Deep Residual Model Predictive Control for Real-World Social Navigation; 2026 \| Diffusion-Steering-Based MPC with a JEPA World Action Model; 2026 \| WorldPlanner: Monte Carlo Tree Sea... |
| 16:09:17 | O27 | `homomorphic predictive coding` | 32 | 1971 \| Predictive coding in a homomorphic vocoder; 1990 \| Homomorphic linear predictive coding: a new estimation algorithm for all-pole speech modelling; 1978 \| Homomorphic Speech Analysis-Synthesi... |
| 16:09:19 | O28 | `encrypted dynamics model` | 318 | 2020 \| Zero-Dynamics Attack on Homomorphically Encrypted Control System; 2025 \| MIETT: Multi-Instance Encrypted Traffic Transformer for Encrypted Traffic Classification; 2023 \| Encrypted Model Pred... |
| 16:09:20 | O29 | `FHE latent dynamics` | 3 | 2025 \| A Low-Latency Hybrid Cryptographic Framework for Secure Spiking Neural Network Inference; 2025 \| Numerical models with an equivalent thermal conductivity approach for heat release characteri... |
| 16:09:23 | O30 | `privacy-preserving model-based reinforcement learning` | 1196 | 2025 \| Privacy-Preserving Intelligence-based Reinforcement Learning for Large Language Model via Homomorphic Encryption; 2025 \| A Privacy-Preserving Phishing Detection System Using Reinforcement Le... |
| 16:09:25 | O31 | `JEPA encryption` | 0 |  |
| 16:09:26 | O32 | `JEPA privacy` | 13 | 2025 \| UI-JEPA: Towards Active Perception of User Intent through Onscreen User Activity; 2026 \| WiFi-JEPA: Self-supervised Learning for WiFi-CSI 3D Human Pose Estimation; 2024 \| A Deep Learning Sys... |
| 16:09:28 | O33 | `JEPA secure inference` | 0 |  |
| 16:09:31 | O34 | `JEPA cryptography` | 10 | 2026 \| Lar Framework: Deterministic Metacognition and Joint-Embedding Predictive Architecture (JEPA) Integration; 2026 \| COMPARATIVE ANALYSIS: JEPA WORLD MODELS VS. DETERMINISTIC MULTIMODAL LLMS IN... |
| 16:09:33 | O35 | `federated JEPA` | 12 | 2026 \| A Framework for Early Sepsis Prediction via Self-Supervised (JEPA) and Federated Representation Learning; 2026 \| JEPA-X v2.0.0: Compiler/Solver-Verified Autonomous Post-Training Suite, Mined... |
| 16:09:35 | O36 | `encrypted latent world model` | 200 | 2025 \| Model Explainability Techniques for Deep Autoencoders in Encrypted Traffic Analysis; 2023 \| Detecting Unknown Encrypted Malicious Traffic in Real Time via Flow Interaction Graph Analysis; 20... |
| 16:09:37 | O37 | `private world model inference` | 787 | 2022 \| Iron: Private Inference on Transformers; 2018 \| Locally Private Bayesian Inference for Count Models; 2019 \| Differentially Private Federated Variational Inference; 2022 \| Practical Private A... |
| 16:09:39 | O38 | `homomorphic latent dynamics` | 10 | 2026 \| Structured Latent Dynamics in Wireless CSI via Homomorphic World Models; 2026 \| Lossless Privacy for Federated Security: Homomorphically-Encrypted Federated Learning Across IoT Intrusion Det... |
| 16:09:41 | O39 | `secure world model` | 23549 | 2026 \| From IT Security to Reality Risk: Securing World-Model Digital Twins in Business Operations; 2017 \| Secure Persuasive Business Models and Business Model Innovation in a World of 5G; 2016 \| E... |
| 16:09:43 | O40 | `FHE self-supervised` | 1 | 2024 \| Privacy Preserving Genomic Data Imputation using Autoencoders |
| 16:36:29 | — | `some later verification queries` | 0 |  |

### 4.2 Full-text probes (JEPA + cryptography; broad but noisy)

Endpoint: `https://api.openalex.org/works?filter=fulltext.search:<query>`. OpenAlex full-text search returned many false positives because terms like "homomorphic", "encrypted", "world model" are polysemous; results were screened by title/abstract. Counts are reported below.


| Time | Query | n | Top returned items (first 8-10) |
|---|---|---|---|
| 16:09:56 | `JEPA homomorphic` | 27 | 2026 \| Structured Latent Dynamics in Wireless CSI via Homomorphic World Models; 2026 \| CSI-JEPA: Towards Foundation Representations for Ubiquitous Wi-Fi Sensing with Minimal Supervision; 2026 \| A J... |
| 16:09:59 | `JEPA encrypted` | 27 | 2026 \| From Research Models to Field Deployment: Building and Scaling a Web-Native Predictive AI Platform Against Retail Inertia; 2026 \| NAGATO: A Common Operating System for Physical Space that Se... |
| 16:10:01 | `JEPA fully homomorphic` | 18 | 2026 \| A JEPA-Based Field-Layer World Model for Bridging Channel Prediction and Estimation; 2026 \| JEPA-Inspired Latent Field Prediction for Sparse-Pilot MIMO-OFDM Channel Reconstruction; 2026 \| De... |
| 16:10:02 | `JEPA CKKS` | 3 | 2023 \| ANALISIS POLA KONSUMSI PANGAN PADA KPM PKH KELURAHAN SAGULUNG KOTA, KECAMATAN SAGULUNG, KOTA BATAM; 2008 \| Travel time prediction for urban networks; 2015 \| Punta di Zambrone (Calabria) – a ... |
| 16:10:05 | `joint embedding predictive architecture encrypted` | 20082 | 2025 \| MIETT: Multi-Instance Encrypted Traffic Transformer for Encrypted Traffic Classification; 2026 \| EHEIR: Efficient Homomorphic Encrypted Inference via Architectural Redesign; 2025 \| Fine-Grai... |
| 16:10:08 | `joint embedding predictive architecture homomorphic` | 7177 | 2026 \| Structured Latent Dynamics in Wireless CSI via Homomorphic World Models; 2025 \| Homomorphic Evaluation Cluster Architecture for Fully Homomorphic Encryption; 2026 \| WHET: Welding Homomorphic... |
| 16:10:10 | `JEPA secure inference` | 276 | 2026 \| VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World Model; 2026 \| JEPA for AI-Native 6G: Predictive Representations and Open Challenges; 2026 \| SC-JEPA: Stabilizing Latent Pre... |
| 16:10:13 | `JEPA privacy-preserving inference` | 390 | 2026 \| JEPA for AI-Native 6G: Predictive Representations and Open Challenges; 2025 \| UI-JEPA: Towards Active Perception of User Intent through Onscreen User Activity; 2026 \| Tutorial on Joint Embed... |
| 16:10:15 | `encrypted world model latent prediction` | 28821 | 2018 \| TAPAS : tricks to accelerate (encrypted) prediction as a service; 2025 \| Model Explainability Techniques for Deep Autoencoders in Encrypted Traffic Analysis; 2024 \| Private SVM Inference on ... |
| 16:10:17 | `homomorphic world model latent dynamics` | 5140 | 2026 \| Structured Latent Dynamics in Wireless CSI via Homomorphic World Models; 2023 \| HEAR: Homomorphically Encrypted Allreduce; 2022 \| Continuous MDP Homomorphisms and Homomorphic Policy Gradient... |
| 16:10:19 | `privacy-preserving JEPA inference` | 390 | 2026 \| JEPA for AI-Native 6G: Predictive Representations and Open Challenges; 2025 \| UI-JEPA: Towards Active Perception of User Intent through Onscreen User Activity; 2026 \| Tutorial on Joint Embed... |
| 16:10:21 | `JEPA encryption` | 57 | 2026 \| From Research Models to Field Deployment: Building and Scaling a Web-Native Predictive AI Platform Against Retail Inertia; 2026 \| The Hallucination-to-Insight Pipeline (HiP): A Source-Agnost... |

## 5. IACR ePrint queries

Endpoint: `https://eprint.iacr.org/search?q=<query>`. Counts are the result header count (0 = "No results"). Exact query strings shown. Queries with parentheses/OR were parsed loosely; where counts looked suspicious, simpler quoted variants were re-run (e.g., `"fully homomorphic" "world model"` count 0).


| Time | ID | Label | Query | n | Top returned items (first 6-8) |
|---|---|---|---|---|---|
| 16:05:10 | E01 | JEPA | `JEPA` | 0 |  |
| 16:05:12 | E02 | joint embedding predictive architecture | `"joint embedding predictive architecture"` | 0 |  |
| 16:05:14 | E03 | joint-embedding predictive architecture | `"joint-embedding predictive architecture"` | 0 |  |
| 16:05:17 | E04 | CryptoJEPA | `CryptoJEPA` | 0 |  |
| 16:05:19 | E05 | world model + fully homomorphic | `"world model" "fully homomorphic"` | 0 |  |
| 16:05:20 | E06 | world model + homomorphic encryption | `"world model" "homomorphic encryption"` | 0 |  |
| 16:05:23 | E07 | world model + encrypted | `"world model" encrypted` | 0 |  |
| 16:05:24 | E08 | world model + secure inference | `"world model" "secure inference"` | 0 |  |
| 16:05:26 | E09 | latent dynamics + encrypted/homomorphic | `"latent dynamics" (encrypted OR homomorphic)` | 0 |  |
| 16:05:29 | E10 | latent prediction + encrypted/homomorphic | `"latent prediction" (encrypted OR homomorphic)` | 0 |  |
| 16:05:31 | E11 | self-supervised + fully homomorphic | `"self-supervised" "fully homomorphic"` | 0 |  |
| 16:05:32 | E12 | self-supervised + homomorphic encryption | `"self-supervised" "homomorphic encryption"` | 0 |  |
| 16:05:35 | E13 | vision transformer + fully homomorphic | `"vision transformer" "fully homomorphic"` | 0 |  |
| 16:05:37 | E14 | action-conditioned + encrypted | `"action-conditioned" encrypted` | 0 |  |
| 16:05:39 | E15 | model predictive control + homomorphic | `"model predictive control" homomorphic` | 0 |  |
| 16:05:41 | E16 | encrypted control | `"encrypted control"` | 1 | 2025/625 \| FHECAP: An Encrypted Control System with Piecewise Continuous Actuation |
| 16:05:43 | E17 | NEXUS | `NEXUS` | 10 | 2024/136 \| Secure Transformer Inference Made Non-interactive (NEXUS, NDSS 2025); 2026/046 \| Euston; 2025/956 \| LEAF |
| 16:05:46 | E18 | Powerformer | `Powerformer` | 6 | 2024/1429 \| Powerformer: Efficient and High-Accuracy Privacy-Preserving Language Model with HE (ACL 2025); 2025/991 \| MOAI; 2024/1881 \| THOR |
| 16:05:48 | E19 | Privformer | `Privformer` | 0 |  |
| 16:05:50 | E20 | CipherFormer | `CipherFormer` | 0 |  |
| 16:05:51 | E21 | JEPA + encryption variant | `JEPA encryption` | 0 |  |
| 16:05:54 | E22 | world model + privacy-preserving | `"world model" "privacy-preserving"` | 0 |  |

## 6. OpenReview queries (ICLR 2026, NeurIPS 2026, ICML 2026, ICLR 2027 submissions)

Endpoint: `https://api2.openreview.net/notes/search?term=<query>&source=forum`. The JEPA sweep returned 862 forum notes (including 2026 venues and ICLR 2027 submissions); titles/abstracts were filtered locally for security/privacy/crypto terms (none found using FHE/cryptography for JEPA inference). Exact phrase queries for JEPA+crypto terms returned 0. Single-term sweeps for homomorphic/encrypted returned 1,000–2,541 hits each (OR-like search); these were filtered locally for JEPA/world-model/self-supervised/latent/vision-transform topics, with no JEPA+FHE hit. Query counts below are API `count` values.


| Time | Type | Query / term | n | Notable hits (filtered) |
|---|---|---|---|---|
| 16:13:13 | OpenReview API2 (notes/search, source=forum) | `JEPA (forum papers, all venues, local filter for security/privacy terms)` | 862 | I Act Therefore I Am: When Is JEPA's Action-Conditioning Enough to Learn Causal Mechanisms? \| ICLR 2027 Conference Submission; PDE-JEPA: Predictive Representation Learning of La... |
| 16:13:17 | OpenReview API2 (notes/search, source=forum) | `"JEPA homomorphic"` | 0 |  |
| 16:13:21 | OpenReview API2 (notes/search, source=forum) | `"JEPA encrypted"` | 0 |  |
| 16:13:25 | OpenReview API2 (notes/search, source=forum) | `"JEPA privacy"` | 0 |  |
| 16:13:29 | OpenReview API2 (notes/search, source=forum) | `"JEPA secure"` | 0 |  |
| 16:13:33 | OpenReview API2 (notes/search, source=forum) | `"JEPA cryptography"` | 0 |  |
| 16:13:37 | OpenReview API2 (notes/search, source=forum) | `"JEPA zero-knowledge"` | 0 |  |
| 16:13:41 | OpenReview API2 (notes/search, source=forum) | `"homomorphic JEPA"` | 0 |  |
| 16:13:45 | OpenReview API2 (notes/search, source=forum) | `"encrypted JEPA"` | 0 |  |
| 16:13:49 | OpenReview API2 (notes/search, source=forum) | `"FHE JEPA"` | 0 |  |
| 16:13:53 | OpenReview API2 (notes/search, source=forum) | `"homomorphic world model"` | 0 |  |
| 16:13:57 | OpenReview API2 (notes/search, source=forum) | `"encrypted world model"` | 0 |  |
| 16:14:01 | OpenReview API2 (notes/search, source=forum) | `"privacy-preserving JEPA"` | 0 |  |
| 16:14:06 | OpenReview API2 (notes/search, source=forum) | `"secure inference" JEPA` | 10000 | EV-JEPA: Elastic V-JEPA for Any Device and Cross-Device Inference \| ICLR 2027 Conference Submission; Secure Transformer Inference \| IACR Cryptol. ePrint Arch. 2023; Secure Trans... |
| 16:14:10 | OpenReview API2 (notes/search, source=forum) | `"JEPA" "fully homomorphic"` | 0 |  |
| 16:14:23 | OpenReview single-term | `homomorphic` | 2541 | ACSSC 2023 \| Homomorphic Evaluation Friendly Vision Transformer Design; Accepted by TMLR \| Homomorphic Self-Supervised Learning; ICLR 2027 Conference Submission \| CGF-Softmax: A... |
| 16:14:29 | OpenReview single-term | `"fully homomorphic"` | 673 | FG 2024 \| Enhancing Privacy in Face Analytics Using Fully Homomorphic Encryption; CoRR 2024 \| Enhancing Privacy in Face Analytics Using Fully Homomorphic Encryption; IEEE Transa... |
| 16:14:36 | OpenReview single-term | `encrypted` | 4084 | ACC 2025 \| Encrypted Machine Learning-Based Model Predictive Control of Nonlinear Systems; ICLR 2027 Conference Submission \| Encrypted Latent KV Caches for FHE-Based LLM Decodin... |
| 16:14:42 | OpenReview single-term | `"homomorphic encryption"` | 2010 | ICLR 2027 Conference Submission \| CGF-Softmax: A Cumulant-Based Softmax Reformulation for Efficient Inference under Homomorphic Encryption; ICNC 2026 \| Privacy-Preserving Federa... |

## 7. GitHub queries

Endpoint: `https://api.github.com/search/repositories?q=<query>&per_page=20`. `total_count` is GitHub's repository count. Repository search covers name/description/topics, not README/code; see access notes. GitHub API repository inspections (README/manifest/code) are recorded in §10.


| Time | Query | total_count | Top repositories |
|---|---|---|---|
| 16:10:45 | `CryptoJEPA` | 1 | Chuang1024/CryptoJEPA \| None |
| 16:10:53 | `JEPA homomorphic` | 0 |  |
| 16:11:00 | `JEPA FHE` | 0 |  |
| 16:11:08 | `encrypted JEPA` | 1 | ThorbenSpankas/7steps-app \| 7steps Mobile PWA (encrypted on-device H-JEPA) |
| 16:11:15 | `private JEPA` | 1 | Srisharan268/demo_jepa_private \| None |
| 16:11:23 | `secure JEPA` | 0 |  |
| 16:11:30 | `JEPA encryption` | 0 |  |
| 16:11:38 | `homomorphic world model` | 5 | Knight1112D/Tienkung_vla_collect_data \| A VLA data collection pipeline for the Tienkung 2.0 PRO robot with homomorphic-arm teleoperation, supporting Inspire Robots 6-DOF dexterous ; thomas-hiddenpeak/economy-of-intell... |
| 16:11:45 | `FHE world model` | 0 |  |
| 16:11:53 | `JEPA privacy` | 6 | ProperProperProper/JEPA-NVIDIA-FREE-LLM-LOCAL-OBLITERATED-GEMINI-HYDRA-AUTOROUTING \| Local NVIDIA-accelerated JEPA and LLM platform with Gemini, Hydra model routing, and privacy-first autonomous inference.; yuto-49/je... |
| 16:12:01 | `JEPA CKKS` | 0 |  |
| 16:12:08 | `encrypted latent dynamics` | 0 |  |

## 8. web_search batches

`web_search` merges its input queries and returns at most 10 displayed sources per batch; `n_results=10` below means 10 displayed sources for the batch, not a total-hit count. Exact query strings are listed. Batches W01-W03 contain the 30 exact brief strings. Batches W04-W21 are synonym, boundary, venue-verification, provenance, Chinese-language, and patent probes.


| Batch | Approx. time | Queries (exact) | Displayed results | Notable hits / screening note |
|---|---|---|---|---|
| W01 | 15:54:30 | `JEPA homomorphic encryption`; `JEPA fully homomorphic encryption`; `encrypted JEPA inference`; `privacy-preserving JEPA`; `secure JEPA inference`; `joint embedding predictive architecture cryptography`; `joint embedding predictive architecture MPC`; `joint embedding predictive architecture secure inference`; `encrypted latent prediction`; `encrypted latent dynamics` | 10 per query (merged batch) | No direct hit. Adjacent: Net-JEPA (JEPA on encrypted network traffic; not cryptographic inference), JEPA-Prune (PII pruning).; No direct hit.; WiFi-JEPA, PhysRF-WorldJEPA (privacy-preserving sensing, no crypto); JEPA-Prune; Lensemble (federated JEPA training).; Lensemble (federated JEPA + privacy primitives, no FHE)... |
| W02 | 15:55:40 | `homomorphic world model`; `privacy-preserving world model`; `encrypted world model`; `FHE world model`; `homomorphic model predictive control`; `encrypted action-conditioned prediction`; `FHE vision transformer`; `FHE latent world model`; `FHE reinforcement learning`; `privacy-preserving representation learning` | 10 per query (merged batch) | Structured Latent Dynamics in Wireless CSI via Homomorphic World Models (JEPA; "homomorphic" = Lie-algebraic, not FHE); Encrypted control/MPC works.; HE-NN distributed MPC (encrypted control); no JEPA.; No direct hit.; Encrypted MPC (HE), encrypted neural-network MPC; no JEPA.; FHE ViT inference papers (e.g., ATLAS)... |
| W03 | 15:56:50 | `CryptoJEPA`; `FHE self-supervised learning`; `encrypted self-supervised vision models`; `secure inference JEPA`; `zero-knowledge JEPA`; `MPC world model`; `homomorphic predictive coding`; `encrypted dynamics model`; `FHE latent dynamics`; `privacy-preserving model-based reinforcement learning` | 10 per query (merged batch) | No prior item; no publication/repo except project.; FL+SSL+Paillier HE; encrypted SSL; no JEPA.; No direct FHE JEPA; generic encrypted vision/SSL.; No direct hit.; No JEPA inference ZKP; JEPA+ZKP identity paper (authorization only); Lensemble proofs deferred.; JEPA world-model MPC planners; no cryptographic MPC.; Sp... |
| W04 | 16:05:00 | `"joint-embedding predictive architecture" encryption`; `"joint embedding predictive architecture" privacy`; `"JEPA" "fully homomorphic"`; `"JEPA" cryptography`; `"JEPA" "secure multi-party computation"`; `"JEPA" "zero-knowledge"`; `"JEPA" "trusted execution environment"`; `privacy-preserving joint embedding predictive architecture`; `secure world model inference`; `encrypted world model inference` | 10 per query (merged batch) | Lensemble; JEPA+ZKP identity; no FHE JEPA.; Lensemble; JEPA-Prune; WiFi/PhysRF; no FHE JEPA.; No direct hit.; Lensemble; no FHE JEPA.; No direct hit; Lensemble secure-aggregation roadmap.; Nsoh 2026 (ZKP authorization, JEPA identity); Lensemble deferred proofs; no inference ZKP.; No direct JEPA+TEE hit.; No direct h... |
| W05 | 16:06:20 | `JEPA adversarial attack`; `JEPA backdoor`; `JEPA privacy leakage`; `JEPA membership inference`; `joint embedding predictive architecture security`; `joint embedding predictive architecture verification`; `JEPA watermark`; `federated JEPA`; `JEPA secure aggregation`; `privacy-preserving JEPA training` | 10 per query (merged batch) | Cracks in Embeddings (JEPA robustness); no crypto.; General JEPA/security; no crypto.; JEPA-Prune; JEPA privacy repo; no crypto.; No direct JEPA membership-inference paper; I-JEPA inversion repo.; JEPA security survey; no crypto.; GAIT/VeriVLA/Assembly-JEPA; no crypto.; Dynamic watermarking (V-JEPA-inspired LDN; rep... |
| W06 | 16:12:00 | `"JEPA" "zero-knowledge proof"`; `"JEPA" "zk" privacy`; `"JEPA" blockchain privacy`; `"joint embedding predictive architecture" "zero-knowledge"`; `"joint embedding predictive architecture" verifiable`; `"JEPA" "secure aggregation"`; `"JEPA" "differential privacy"`; `"JEPA" "homomorphic" 2026`; `"encrypted JEPA"`; `"privacy-preserving" "joint embedding predictive architecture"` | 10 per query (merged batch) | Nsoh 2026; Lensemble; no inference ZKP.; No direct hit.; StarkNet academic-trajectory JEPA paper (blockchain record privacy; no crypto inference).; Lensemble (deferred proofs); GAIT verification.; Lensemble; no FHE.; Lensemble; federated JEPA; Nsoh (DP audit logging); no FHE.; Structured Latent Dynamics homomorphic ... |
| W07 | 16:15:30 | `NEXUS secure transformer inference homomorphic encryption`; `PowerFormer Park ACL 2025 secure transformer inference`; `PrivFormer transformer private inference`; `MPCViT privacy-preserving vision transformer inference`; `encrypted latent world model`; `private world model inference`; `secure latent dynamics model`; `privacy-preserving JEPA inference`; `FHE world model 2026`; `homomorphic latent dynamics` | 10 per query (merged batch) | NEXUS (NDSS 2025; ePrint 2024/136); no JEPA.; Powerformer ACL 2025; no JEPA.; Privformer (EuroS&P 2023, 3-party MPC); no JEPA.; MPCViT ICCV 2023; no JEPA.; No direct hit.; No direct hit; generic private inference.; No direct hit; encrypted control/RNN MPC.; Structured Latent Dynamics Wireless CSI (algebraic homomorp... |
| W08 | 16:17:00 | `trusted execution environment world model inference`; `secure multi-party computation world model`; `confidential world model inference`; `federated world model privacy`; `homomorphic encryption model predictive control neural network`; `encrypted dynamics model neural network`; `FHE latent dynamics model`; `FHE predictive coding`; `privacy-preserving latent prediction`; `encrypted visual encoder predictor` | 10 per query (merged batch) | No JEPA+TEE paper; industry TEE world-model infrastructure news (not a system/paper).; Roadmap/position mentions SMPC/TEE for federated world models; no JEPA system.; No direct hit.; FedWM-Guard/FedWorld; no FHE JEPA.; ERNN-MPC (ACC 2026; CEP 2026); no JEPA.; Encrypted RNN-MPC; no JEPA.; No FHE JEPA. |
| W09 | 16:20:30 | `"encrypted-domain augmentations" self-supervised`; `"encrypted-domain tokens" pretraining`; `S1047320326001410`; `"encrypted image" "momentum contrastive" self-supervised homomorphic`; `"Encrypted Neural Network Modeling and Predictive Control" ERNN-MPC`; `"Keyed Chaotic Dynamics for Privacy-Preserving Neural Inference"` | 10 per query (merged batch) | EMF (JVCIR 2026; JPEG-compliant encrypted images, momentum contrastive + encrypted masked modeling; not FHE/JEPA).; EMF; encrypted-domain SSL; not FHE.; EMF article PII; JVCIR 2026.; EMF; no FHE/JEPA.; ERNN-MPC (ACC 2026; CEP 2026); encrypted RNN+MPC; no JEPA.; Lightweight keyed chaotic masking; not FHE/JEPA. |
| W10 | 16:22:00 | `I-JEPA CVPR 2023 openaccess`; `V-JEPA 2 NeurIPS 2025 venue`; `LeJEPA ICLR 2026 openreview`; `LeWorldModel NeurIPS 2026 openreview`; `Privformer Privacy-preserving Transformer with MPC arXiv Akimoto`; `Iron Private Inference on Transformers arXiv 2207`; `BOLT Privacy-Preserving Accurate and Efficient Inference for Transformers arXiv`; `OpenFHE ePrint 2022/915`; `CKKS Homomorphic Encryption for Arithmetic of Approximate Numbers ePrint 2016/421`; `A Path Towards Autonomous Machine Intelligence OpenReview BZ5a1r-kVsf 2022` | 10 per query (merged batch) | CVF confirms CVPR 2023, pages 15619-15629 (arXiv comment field incorrectly says ICCV).; No formal venue confirmed; OpenReview indexes as CoRR 2025.; No original LeJEPA venue found; arXiv only.; Confirmed NeurIPS 2026 poster (OpenReview kuiP90C6Mk).; EuroS&P 2023; no arXiv found.; NeurIPS 2022; code at xingpz2008/Iro... |
| W11 | 16:23:00 | `"A Path Towards Autonomous Machine Intelligence" LeCun 2022 pdf openreview BZ5a1r-kVsf`; `LeCun 2022 A Path Towards Autonomous Machine Intelligence version 0.9.2 June 27 2022`; `site:openreview.net BZ5a1r-kVsf` | 10 per query (merged batch) | Confirmed OpenReview preprint URL BZ5a1r-kVsf.; Confirmed version/date.; Citations confirm; OpenReview page requires browser verification. |
| W12 | 16:24:00 | `github facebookresearch I-JEPA`; `github facebookresearch V-JEPA`; `github facebookresearch V-JEPA 2`; `github LeJEPA code`; `github VL-JEPA code`; `github NEXUS secure transformer inference`; `github Powerformer secure transformer inference`; `github BOLT transformer private inference`; `CipherFlow github` | 10 per query (merged batch) | Official code facebookresearch/ijepa.; Official code facebookresearch/jepa.; Official code facebookresearch/vjepa2.; galilai-group/lejepa.; No official repo verified; third-party MLX implementation only.; zju-abclab/NEXUS (RNS-CKKS, non-interactive).; No official code verified.; Clive2312/BOLT.; loopleap-lab/CipherF... |
| W13 | 16:25:00 | `BOLT transformer inference HE MPC hybrid`; `BOLT privacy-preserving inference transformers homomorphic encryption MPC scheme` | 10 per query (merged batch) | BOLT is hybrid HE+MPC (BFV/HE for MatMul, MPC for nonlinearities).; Same; confirms hybrid. |
| W14 | 16:26:00 | `VL-JEPA official code github facebookresearch`; `Powerformer ACL 2025 code github`; `CipherFormer code github`; `Iron private inference transformers code github` | 10 per query (merged batch) | No official code found.; No official code found; unrelated Powerformer papers dominate.; xingpz2008/Iron. |
| W15 | 16:26:40 | `CryptoNets ICML 2016 PMLR 48 pages 201`; `CryptoNets Applying Neural Networks to Encrypted Data PMLR`; `Homomorphic Encryption for Arithmetic of Approximate Numbers ASIACRYPT 2017 pages` | 10 per query (merged batch) | PMLR v48, pp. 201-210; URL proceedings.mlr.press/v48/gilad-bachrach16.html.; Confirmed PMLR/ICML 2016.; LNCS 10624, pp. 409-437, DOI 10.1007/978-3-319-70694-8_15. |
| W16 | 16:27:20 | `zkCNN Zero Knowledge Proofs for Convolutional Neural Network Predictions and Accuracy CCS 2021`; `Mystique Efficient Conversions for Zero-Knowledge Proofs with Applications to Machine Learning USENIX 2021` | 10 per query (merged batch) | CCS 2021, DOI 10.1145/3460120.3485379; ePrint 2021/673.; USENIX Security 2021, pp. 501-518; ePrint 2021/730. |
| W17 | 16:28:30 | `encrypted predictive representation learning`; `privacy-preserving joint embedding predictive`; `secure self-supervised learning homomorphic encryption`; `homomorphic encryption latent space prediction`; `FHE latent prediction`; `cryptographic world model`; `verifiable JEPA`; `JEPA CKKS`; `JEPA OpenFHE`; `JEPA homomorphic github` | 10 per query (merged batch) | No direct FHE JEPA; BYOL privacy, JHU-VPT(JEPA), Dynamic/ME-JEPA audit runtime.; Privacy-preserving sensing JEPA works; no FHE.; BYOL privacy; PRISM-FedSeg; no JEPA.; HE latent CXR classification; no JEPA.; No direct hit.; Hashes/audit/verification JEPA runtimes; no FHE inference.; GAIT; Lensemble (deferred proofs);... |
| W18 | 16:29:10 | `site:github.com JEPA CKKS`; `site:github.com JEPA "homomorphic encryption"`; `site:github.com "JEPA" "secure inference"`; `site:huggingface.co JEPA homomorphic` | 10 per query (merged batch) | No code hit.; No FHE JEPA code hit.; No FHE JEPA code hit; Lensemble, local JEPA rooms.; No FHE JEPA model. |
| W19 | 16:30:00 | `AbdelStark JEPA STARK proof`; `STARK proofs JEPA inference`; `verifiable JEPA inference proof`; `JEPA zero-knowledge inference proof`; `CodeLeWM JEPA`; `Lensemble STARK JEPA` | 10 per query (merged batch) | STARK/verifiable-intelligence claims; Lensemble RFC-0006 proof layer deferred (Phase 2); no implemented JEPA proof system.; No direct hit.; No direct JEPA inference ZKP; Nsoh authorization ZKP; Lensemble deferred.; CodeLeWM (JEPA-style code world model, Zenodo 2026); no crypto/FHE.; Lensemble RFC-0006; proofs future... |
| W20 | 16:31:00 | `JEPA trusted execution environment`; `confidential JEPA inference`; `JEPA SGX enclave`; `world model trusted execution environment privacy`; `encrypted latent dynamics JEPA 2026` | 10 per query (merged batch) | No JEPA+TEE paper.; No direct hit.; Industry/blog TEE world-model infrastructure; no JEPA+FHE paper. |
| W21 (Chinese-language + patent/residual-risk probes) | 16:36:39 | `JEPA 同态加密`; `联合嵌入预测架构 同态加密`; `JEPA 隐私计算 安全推理`; `JEPA patent homomorphic encryption`; `joint embedding predictive architecture patent privacy inference` | 10 per query (merged batch) | No direct FHE JEPA hit; results unrelated/Chinese blog and general HE inference.; No direct hit.; No direct hit; JEPA-Prune and general privacy/security.; No relevant patent hit.; No relevant patent hit; generic patent/HE docs. |

## 9. Failed or limited source attempts

| Source | Query / endpoint | Outcome |
|---|---|---|
| Google Scholar | `https://scholar.google.com/scholar?q="JEPA"+"homomorphic+encryption"` (web_fetch) | Fetch failed (JS/browser block). Substituted with OpenAlex/arXiv/OpenReview/ePrint/web_search. |
| Semantic Scholar Graph API | `/paper/search`, `/paper/search/bulk` (`JEPA homomorphic`) | Persistent HTTP 429 after repeated backoff. |
| DBLP API | `https://dblp.org/search/publ/api?q=JEPA%20homomorphic&format=json&h=5` and mirrors | Anubis anti-bot challenge (HTTP 202) on all mirrors. |
| Crossref API | batch verification of 30 titles (`.work/lit/crossref_verify.py`) | Persistent HTTP 429; metadata verified through other sources instead. |
| OpenReview direct venue endpoint | `/notes?invitation=...&limit=1` | HTTP 403; used `/notes/search` + local venue filtering. |
| GitHub code search | unauthenticated code search for JEPA+FHE | Not available without auth; used repository search + web_search `site:github.com`. |
| OpenAlex | some late verification probes | Intermittent HTTP 429; earlier records retained; remaining metadata verified via other sources. |
| Publisher pages | ScienceDirect, ACM DL, some IEEE pages | Bot challenge/403; abstracts/DOIs cross-checked via OpenAlex/Crossref/ACL/CVF/ePrint/NSF PAR. |

## 10. Full-text / artifact inspections

To avoid title-only judgments, the following were inspected beyond the abstract (PDF text via `pdftotext`, HTML, or repository source; files under `.work/lit/pdfs`, `.work/lit/txt`):

- **Lensemble** — README, SPEC, RFC-0006, repository tree. Evidence: privacy path is DP/secure-aggregation *primitives*, live coordinator still commits from visible deltas; no end-to-end secure-aggregation/DP claim; proof layer deferred. Action: not a prior FHE-JEPA inference system.
- **BYOL privacy framework (Riad et al. 2025)** — full NSF PAR PDF. Evidence: PySEAL used to "simulate encrypted gradient aggregation"; only final-layer gradients; HE not used for visual encoder/predictor inference; no action-conditioned latent prediction. Action: near-miss, not a competitor.
- **Poly-GRACE (Pandey 2025)** — PDF. Evidence: HE-compatibility analysis and polynomial GCN/contrastive loss; experiments reported on graph node classification without an encrypted-execution evaluation; no JEPA/action conditioning. Action: boundary only.
- **Dynamic Watermarking + LDN (Parameshwaran et al. 2026)** — PDF. Evidence: V-JEPA-inspired encoder and action-conditioned latent dynamics network (LDN); replay-attack watermarking, "secure" = attack detection; no encryption/FHE. Action: adjacent security work, not cryptography.
- **When the World Lies (Riaño et al. 2026)** — PDF. Evidence: checkpoint backdoors on latent world models (e.g., LeWM); no FHE. Action: JEPA security context only.
- **HE CXR (Kim et al. 2025)** — PDF. Evidence: VQGAN compression occurs client-side before CKKS encryption; encrypted CNN classifier only; no JEPA.
- **Federated ViT + HE (Amin et al. 2026)** — PDF. Evidence: ViT [CLS] tokens encrypted for aggregation; server classifier on ciphertext; ViT encoder itself is client-side plaintext; no JEPA.
- **HE-RNN MPC (Kong et al. 2026)** — abstract + metadata; process-control RNN, no visual encoder/JEPA.
- **CipherFlow (Zhang et al. 2026)** — PDF. Evidence: compiler evaluated on BERT-base and ViT-B/16 only; no JEPA workload.
- **OpenFHE/Genomic/CXR/etc. abstracts** — read in full where accessible; see `refs_verified.csv` notes.
- **Repositories**: Lensemble, Net-JEPA/Net-JEPA Hugging Face card, 7steps-app source (AES-GCM weights at rest; WASM local inference), Kharoh/jepa-privacy, I-JEPA-Inversion-Attacks, NEXUS, BOLT, Iron, MPCViT, CipherFlow, LeWM, I-JEPA, V-JEPA, V-JEPA 2, LeJEPA.

## 11. Screening rules and exclusions

A candidate was treated as a **direct competitor** only if it (i) implements or evaluates encrypted inference for a JEPA with a context encoder + target/EMA encoder + latent predictor (or an action-conditioned latent world model in the JEPA family), (ii) encrypts the visual encoding and the latent prediction path such that the server does not see inputs, latents, or actions, and (iii) provides an end-to-end evaluation. No candidate met all three.

Common exclusion categories:

1. **JEPA for privacy, not cryptography for JEPA** — e.g., WiFi-JEPA, PhysRF-WorldJEPA, JEPA-Prune, Net-JEPA, JHU-VPT(JEPA), JEPA+blockchain education. Privacy is a domain property (camera-free sensing, PII mitigation, encrypted traffic analysis) or JEPA is used as a privacy defense, not an encrypted-inference mechanism.
2. **"Homomorphic" as algebra, not encryption** — Naoumi et al. 2026 (Lie-algebraic transitions); Keller et al. 2023 (equivariant/"homomorphic" SSL). Both are explicitly non-cryptographic.
3. **Generic FHE/MPC transformer or secure-inference systems** — THE-X, Iron, BOLT, NEXUS, PowerFormer, CipherFormer, BLB, PrivFormer, MPCViT, CipherFlow, MOAI, etc. They establish feasibility of private transformer/LLM inference; none construct or evaluate a JEPA (two encoders, action-conditioned predictor, latent rollout/planning).
4. **Encrypted control / RNN prediction / RL** — Alexandru et al. 2018; Kong et al. 2026; Suh et al. 2025; Holaza et al. 2026. Low-dimensional process control or value iteration; no visual JEPA encoder/predictor.
5. **FHE/HE + SSL without JEPA** — genomic FHE autoencoder; BYOL privacy framework (simulated HE gradients); Poly-GRACE (HE-compatible graphs); EMF (JPEG encrypted-domain SSL, not FHE); HE CXR latent classification; federated ViT+HE aggregation. All lack JEPA's action-conditioned latent prediction and end-to-end encrypted inference.
6. **JEPA security/privacy attacks and verification without cryptography** — Spoofing LeWM, When the World Lies, round-trip checks, GAIT, I-JEPA inversion repo, JEPA-privacy repo. Relevant motivation/threat context, but no encryption.
7. **JEPA + ZKP** — Nsoh 2026 uses ZKP for authorization and DP for audit logging, with a JEPA behavioral engine; no JEPA inference proof. Lensemble defers cryptographic contribution proofs (RFC-0006, Phase 2). No ZK-JEPA inference found.
8. **Encrypted weights at rest / local inference** — 7steps-app ("encrypted on-device H-JEPA") uses AES-GCM weight encryption and on-device plaintext WASM inference; not FHE, not two-party encrypted computation.
9. **Low-quality/self-published/crypto-adjacent JEPA runtimes** — e.g., Zenodo "audited"/"verified" JEPA runtimes use hash chains/audit logs, not cryptographic inference; excluded as not FHE and not peer-reviewed.

## 12. Reproducibility and counts

- Raw JSONL entries: **324**; unique query strings: **313**; sources: **14**.
- Brief queries confirmed: **30 / 30 on OpenAlex**, **30 / 30 on web_search**, and **30 / 30 Boolean-mapped on arXiv**.
- No credentials used; no CryptoJEPA repo cloned/pushed; no repository code was modified.
- Audit time: **2026-12-15T16:44:23+08:00** (Asia/Shanghai). Final re-audit before release is recommended; see `novelty_audit.md` §Threats to validity.

---

## 13. Final-design re-audit — targeted web searches (2026-12-15 ~18:02–18:04 CST)

**Purpose.** The M0 audit (§1–§12) closed at 16:36 and assessed the target contribution before the final model and FHE design were fixed. After the final design (CryptoJEPA-Tiny with a frozen official LeWM target encoder used offline; FHE graph = context encoder + action encoder + predictor; polynomial RMSNorm; Naive/Reuse/Packed) and the first single-candidate FHE smoke test were complete, a short targeted re-audit was run to check whether any concurrent FHE-JEPA work had appeared or been missed. This supplements, and does not replace, the full M0 search and the pre-release re-audit recommended in `novelty_audit.md`.

**Method.** Three interactive `web_search` batches (4 query entries each; merged top-10 sources per batch). Google Scholar, Semantic Scholar, DBLP and unauthenticated GitHub code search remained unavailable/rate-limited exactly as documented in §9; no new source was added to `references.bib` from these searches (none is a direct FHE-JEPA work; nearest works are already in the verified reference list). Raw JSONL was not extended: the 324 entries in `search_log.jsonl` are the M0 collector log; the searches below are logged here, as with the earlier interactive `web_search` batches (§5–§8).

| Batch | Time (CST) | Queries | Relevant results and assessment |
|---|---|---|---|
| A | ~18:02 | `fully homomorphic JEPA`; `homomorphic joint embedding predictive architecture`; `encrypted world model homomorphic inference 2025 2026`; `JEPA CKKS OpenFHE secure latent prediction` | **No direct FHE-JEPA work.** Nearest hits: Naoumi et al., *Structured Latent Dynamics in Wireless CSI via Homomorphic World Models* (2026) — JEPA world model where "homomorphic" denotes Lie-algebraic latent transitions, **not** homomorphic encryption ([ar5iv](https://ar5iv.labs.arxiv.org/html/2603.20048)); CKKStream (arXiv:2612.19702v1, Dec 2026) — memory-efficient **FHE LLM** inference with quantized plaintext weight streaming, not a JEPA ([arXiv](https://arxiv.org/pdf/2612.19702v1)); an OpenFHE CKKS activation-approximation article (generic nonlinearities, no JEPA) ([Springer](https://link.springer.com/article/10.1007/s44163-026-01915-8)); a JEPA overview page with no cryptography ([aegean.ai](https://aegean.ai/book/world-models/jepa)). |
| B | ~18:03 | `encrypted JEPA inference homomorphic encryption`; `privacy-preserving JEPA secure inference 2026`; `FHE latent world model action-conditioned prediction`; `homomorphic encryption latent dynamics world model` | **No direct FHE-JEPA work.** Relevant/adjacent only: Lensemble specification — federated action-conditioned JEPA world models; no FHE, secure aggregation/DP not claimed live ([SPEC.md](https://github.com/AbdelStark/Lensemble/blob/083e11797c884c8432649608918a8a4a7914013e/SPEC.md)); a 2026 survey *JEPA for autonomous vehicle safety and security* (Advanced Engineering Informatics) that discusses privacy protection as a topic but presents no encrypted/FHE inference system ([ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1474034626002909)); Naoumi et al. again (Lie-algebraic "homomorphic", not FHE) ([alphaXiv](https://www.alphaxiv.org/zh-TW/abs/2603.20048)). Other hits were unrelated world-model/VSA/Zenodo preprints without encryption. |
| C | ~18:04 | `"homomorphic" "JEPA" encryption`; `"encrypted" "joint embedding predictive architecture"`; `CryptoJEPA`; `secure inference joint embedding predictive architecture 2026` | **No direct FHE-JEPA work and no independent prior use of "CryptoJEPA"**; Naoumi et al. and the AV-JEPA survey again; generic encrypted-domain feature-extraction material (Lacuna) that is not FHE and not JEPA ([Lacuna](https://lacuna.tiptreesystems.com/direction/feature-extraction-in-the-encrypted-domain/txn_0aba9367139346ca943c062e129918ac)); an unrelated self-published "DP/ZK/HE" reasoning-architecture preprint. |

**Assessment.** The final-design re-audit found **no direct prior work on end-to-end FHE inference for a JEPA**, and no new near-miss that changes the verdict of §1. The closest works remain: Lensemble (federated JEPA training; no FHE; no live secure aggregation/DP claim), BYOL privacy (simulated HE gradient aggregation; not JEPA; no encrypted inference), generic FHE transformer/LLM inference (e.g., NEXUS, PowerFormer, CipherFlow, MOAI; and the generic 2026 FHE-LLM system CKKStream noted above), encrypted control/RL/MPC (low-dimensional; not visual JEPA), and JEPA security/privacy work without cryptography. The claim must stay scoped as in `novelty_audit.md` §12/§13: **to the best of our knowledge, no prior work implements end-to-end FHE inference for a JEPA; CryptoJEPA-Tiny is the v0.1 instantiation, with the frozen LeWM target encoder offline and the FHE graph covering the context encoder, action encoder and action-conditioned predictor.** This does not claim first FHE transformer/vision/SSL inference, encrypted JEPA training, encrypted LeWM-scale inference, or encrypted planning/rollout.

**Counts (cumulative).** M0: 21 web_search batches / 149 query entries (plus collector APIs; 324 raw JSONL entries). Final-design re-audit: +3 batches / +12 query entries → **24 web_search batches / 161 query entries** (these 12 are logged here only; `search_log.jsonl` remains the 324-entry M0 collector log).
