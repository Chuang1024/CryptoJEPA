# Independent reference authenticity audit — CryptoJEPA paper

**Auditor:** independent verification pass (DeepSeek agent) for the CryptoJEPA LaTeX source
**Audit date:** 16 December 2026
**Scope:** all 49 entries in `paper/references.bib` (synced to `research/references.bib`),
i.e. the 49 works cited in the paper and listed in its References section ([1]–[49]).
**Search cutoff of the underlying novelty audit:** 15 December 2026.

This report answers three questions: (i) does every reference correspond to a real,
locatable work; (ii) are the bibliographic metadata (title, authors, year, venue,
DOI/arXiv ID/URL) correct; and (iii) should any entry be corrected, flagged or deleted.
No reference was added or removed, and the printed citation numbering was kept identical
([1]–[49] map to the same works as before this pass).

## 1. Method and sources checked

| Check | Source used | Coverage |
|---|---|---|
| arXiv records | arXiv API `export.arxiv.org/api/query` (title, authors, publication date, comments, journal ref) | all 29 entries with an arXiv ID |
| DOI metadata | Crossref REST API (`api.crossref.org/works`, title, authors, container, date) | all 20 entries with a DOI |
| Venue pages | PMLR v48 page (CryptoNets); IACR ePrint 2022/915 (OpenFHE author list); NeurIPS 2026 virtual pages for LeWM (poster 150076) and CipherFlow (poster 155825); ICLR 2026 virtual page for VL-JEPA (poster 10006956); OpenReview/ICLR references for MOAI (`qJn4HtTzhH`) and VL-JEPA (`tjimrqc2BU`) via search snippets (OpenReview is JS/browser-gated for direct fetch) | 2026 venue claims |
| Journal/venue indexes | OpenAlex record for Keller et al. (TMLR 2023); arXiv comments/journal refs; Crossref container titles | TMLR, ACL, USENIX, NDSS, ICC, ICNC, etc. |
| Code/data artifacts | GitHub pages: `AbdelStark/Lensemble`, `Stinson-83/Net-JEPA`, `ThorbenSpankas/7steps-app`, `Kharoh/jepa-privacy`, `YXlh-64/I-JEPA-Inversion-Attacks`; Hugging Face model card `kritikahd007/net-jepa`; LeWM repo commit `8edfeb3…`; HF dataset `quentinll/lewm-pusht`; SPEC.md for Lensemble | all 5 GitHub-only entries + paper-associated artifacts |

Checks were performed on 16 December 2026. API records were compared against the BibTeX
fields with normalised titles and first-author surnames; all 29 arXiv records and all 20
DOI records matched (see §4 for the small number of explainable discrepancies).

**Not re-audited here:** the scientific content claims about each cited work (e.g. "3-party
MPC", "no FHE") were produced by the companion related-work analysis in
`research/related_work.md` / `research/novelty_audit.md` and were only spot-checked for
consistency with the cited venue/abstract; no code or full-text reproduction of cited
systems was performed. The novelty claim itself is outside the scope of this reference
authenticity check.

## 2. Headline results

- **49 / 49 references correspond to real, locatable works.**
- **0 fabricated entries; 0 entries recommended for deletion.** Every entry is cited in the
  paper (49 keys = 49 `\cite` keys, no missing/unused keys), and each supports a specific
  claim in the related-work, positioning, security or limitation sections.
- **Identifier coverage:** 29 entries carry an arXiv ID (all resolve; title/first author
  match); 20 carry a DOI (all resolve via Crossref; title/first author match). Seven entries
  have both arXiv and DOI; 35 have one of the two; seven have neither (5 GitHub repositories,
  1 PMLR paper, 1 OpenReview position paper) and were checked on their landing pages.
- **All 2025–2026 and arXiv 26xx entries were verified individually** (see §4): the
  LeWorldModel (arXiv:2603.19312, NeurIPS 2026), VL-JEPA (arXiv:2512.10942, ICLR 2026),
  CipherFlow (arXiv:2611.01450, NeurIPS 2026), MOAI (arXiv:2611.13641, ICLR 2026), and the
  2026 preprints on JEPA security, control, wireless and privacy all exist with the stated
  titles and authors.
- **Metadata corrections applied (4 substantive + 1 diacritic):**
  `zeng2023mpcvit` year 2022→2023 and author `Tan Jin`→`Jin Tan`; `pang2024bolt` author
  `Thomas H. Schneider`→`Thomas Schneider`; `dowlin2016cryptonets` author order set to the
  PMLR order (Gilad-Bachrach first; [16] unchanged); `chen2026vljepa` `Théo`→`Theo`
  Moutakanni.
- **Editorial `note` fields removed from all 49 entries** (as requested): the printed
  references no longer carry trailing comments such as "EuroS&P 2023; 3-party MPC; no arXiv
  version verified." or "Included PDF is a different paper…". 13 arXiv preprints now use
  `howpublished = {arXiv preprint arXiv:XXXX.XXXXX}`, 20 DOI entries no longer print a
  duplicate `https://doi.org/…` URL, and the BibTeX was synced to
  `research/references.bib`. Reference numbering is unchanged.
- **No entry required a corrected DOI, arXiv ID, title or venue.** One author-name
  convention difference (`riad2025byolprivacy`, see §5) and one camera-ready author-list
  discrepancy (`chen2026vljepa`, see §5) are flagged for the author; only the Riad change
  would move a reference number, so it was not applied.
- **Caveats removed rather than silently dropped:** three older editorial notes contained
  claims we could not independently confirm (LeWM OpenReview ID, WiFi-JEPA LNCS DOI, a
  YXlh repository PDF detail) and several ePrint IDs were editorial annotations only. These
  notes were removed; the underlying references remain verified for their core
  identifiers. Details in §5 and §6.

## 3. What changed in the BibTeX (and why)

1. **All 49 `note` fields deleted** (and the trailing editorial sentences disappeared from
   the printed references). Where a note carried a useful fact for readers, the fact is
   already in the paper text (e.g. "homomorphic" = equivariant, not HE; BYOL privacy uses
   simulated HE; Lensemble primitives are not live).
2. **Preprint presentation.** 13 `@misc` arXiv entries that previously relied on `eprint`
   (not printed by `plainnat`) now carry
   `howpublished = {arXiv preprint arXiv:XXXX.XXXXX}`, so the arXiv ID is visible in the
   reference list.
3. **No redundant DOI URLs.** For the 20 entries with a DOI, the `url` field is removed
   (the DOI is printed and linked); arXiv URLs are kept where they add a distinct link
   (e.g. ICLR/NeurIPS/USENIX entries without a DOI), and URLs remain for the 5 GitHub
   repositories and the OpenReview/PMLR entries.
4. **Metadata corrections:** see §2 and §7. `paper/references.bib` and
   `research/references.bib` are now byte-identical.
5. **Numbering preserved.** The `.bbl` key order before and after the pass is identical
   ([1] Akimoto … [49] Zhang). The CryptoNets author-order correction keeps [16] because
   the entry still sorts between Dhar [15] and Hao [17]. The one correction that *would*
   renumber references (Riad first name, §5.1) was deliberately not applied.

## 4. Per-reference audit ([1]–[49] in printed order)

Evidence codes: arXiv = arXiv API record checked (title/first-author match); DOI = Crossref
record checked (title/first-author match); GitHub/PMLR/OpenReview = landing page checked.
Titles are abbreviated here; full titles are in `references.bib`. "Status" is one of
Verified / Verified; corrected / Verified; flag (see §5).

| # | Key | Title (abbrev.) | Evidence | Status | Venue / notes |
|---|---|---|---|---|---|
| 1 | `akimoto2023privformer` | Privformer: Privacy-preserving Transformer with MPC | DOI (Crossref: title/first author match) | Verified | EuroS&P 2023; DOI 10.1109/EuroSP57164.2023.00031 (Crossref). |
| 2 | `alexandru2018cloudmpc` | Cloud-based MPC with Encrypted Data | arXiv:1803.09891 (API: title/first author match) | Verified | CDC 2018; arXiv:1803.09891 (comment: full version of the CDC 2018 work). |
| 3 | `amin2026fedvit` | Privacy-Preserving Federated Vision Transformer Learning Leveraging Li… | arXiv+DOI | Verified | arXiv:2511.20983 (journal ref IEEE ICNC 2026) and DOI 10.1109/ICNC68183.2026.11416875 (Crossref: ICNC 2026, 4 authors match). |
| 4 | `assran2023ijepa` | Self-Supervised Learning from Images with a Joint-Embedding Predictive… | arXiv+DOI | Verified | arXiv:2301.08243 and DOI 10.1109/CVPR52729.2023.01499 (Crossref: CVPR 2023, pp. 15619–15629). **Caveat:** the arXiv comment field says ICCV 2023, but the DOI/Crossref/CVF record is CVPR 2023; the paper uses CVPR. The old note about this was removed. |
| 5 | `assran2025vjepa2` | V-JEPA 2: Self-Supervised Video Models Enable Understanding, Predictio… | arXiv | Verified | arXiv:2506.09985 (2025-06-11), title/first author match; 29 authors; arXiv API splits 'Mojtaba Komeili' into two author records, so the true count is 29, matching the bib. Preprint; no formal venue claimed. |
| 6 | `albadawi2022openfhe` | OpenFHE: Open-Source Fully Homomorphic Encryption Library | DOI+ePrint | Verified | DOI 10.1145/3560827.3563379 (WAHC 2022, Crossref) and IACR ePrint 2022/915 (23 authors, matching the bib). Crossref lists 21 authors (omits two); title in Crossref is truncated to 'OpenFHE'. ePrint 2022/915 author list was checked directly. |
| 7 | `bakhta2026lensemble` | Lensemble: Research stack for reproducible federated training and eval… | GitHub | Verified | Repo `AbdelStark/Lensemble` HTTP 200; SPEC.md v0.1 by Abdelhamid Bakhta (2026-06-02), title/summary match. Cited as a GitHub/spec corpus; live cryptographic claims not audited (text says primitives are not live). |
| 8 | `balestriero2025lejepa` | LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heu… | arXiv:2511.08544 (API: title/first author match) | Verified | arXiv:2511.08544 (2025-11); preprint, no formal venue claimed. |
| 9 | `bardes2024vjepa` | Revisiting Feature Prediction for Learning Visual Representations from… | arXiv:2404.08471 (API: title/first author match) | Verified | TMLR 2024; arXiv:2404.08471. (The old note warning against arXiv:2404.13501 was removed; 2404.08471 is the V-JEPA paper.) |
| 10 | `bhonsikar2026spoofing` | Spoofing the Latent State: Imperceptible Goal-Image Attacks Derail Pla… | arXiv:2611.00427 (API: title/first author match) | Verified | arXiv:2611.00427; preprint. |
| 11 | `chen2026vljepa` | VL-JEPA: Joint Embedding Predictive Architecture for Vision-language | arXiv | Verified; flag | arXiv:2512.10942 (2025-12-11); ICLR 2026 poster `iclr.cc/virtual/2026/poster/10006956`. **Author-list flag:** ICLR page lists 9 authors (incl. Lei Yu; no Jade Yu/Yejin Bang) while arXiv v2/HAL list 10 (incl. Jade Yu, Yejin Bang); bib follows arXiv v2. Check camera-ready before submission. 'Théo'→'Theo' applied to match arXiv/HAL. |
| 12 | `chen2022thex` | THE-X: Privacy-Preserving Transformer Inference with Homomorphic Encry… | arXiv+DOI | Verified | arXiv:2206.00216 and DOI 10.18653/v1/2022.findings-acl.277 (Findings of ACL 2022; Crossref). |
| 13 | `cheon2017ckks` | Homomorphic Encryption for Arithmetic of Approximate Numbers | DOI (Crossref: title/first author match) | Verified | ASIACRYPT 2017, LNCS 10624, pp. 409–437; DOI 10.1007/978-3-319-70694-8_15 (Crossref). |
| 14 | `comi2026gait` | GAIT: Verifying AI Agents' Conduct Against Their Declared Intent with … | arXiv:2612.14080 (API: title/first author match) | Verified | arXiv:2612.14080; preprint; code `comidan/agent-gait` in arXiv comment. |
| 15 | `wang2026netjepa` | Net-JEPA: Context-Aware Flow Embeddings for Encrypted Network Traffic | GitHub+HF | Verified; key quirk | Repo `Stinson-83/Net-JEPA` HTTP 200; Hugging Face model card `kritikahd007/net-jepa` titled 'Net-JEPA — Context-Aware Flow Embeddings for Encrypted Network Traffic', authors Archisman Dhar and Kritik Gupta (matches bib). **Note:** citation key `wang2026netjepa` does not match the authors; key retained so citation numbers do not change. |
| 16 | `dowlin2016cryptonets` | CryptoNets: Applying Neural Networks to Encrypted Data with High Throu… | PMLR | Verified; corrected | PMLR v48:201–210, 2016 page checked (title, venue, pages). **Corrected:** author order set to the PMLR order (Gilad-Bachrach first, then Dowlin, Laine, Lauter, Naehrig, Wernsing); reference number [16] is unchanged because it still sorts between Dhar [15] and Hao [17]. |
| 17 | `hao2022iron` | Iron: Private Inference on Transformers | DOI (Crossref: title/first author match) | Verified | NeurIPS 2022; DOI 10.52202/068431-1143 (Crossref). No arXiv version claimed. |
| 18 | `holaza2026encryptedmpc` | Safety and Security: Experimental Validation of Encrypted Model Predic… | arXiv:2607.21136 (API: title/first author match) | Verified | arXiv:2607.21136 (2026-07-23); preprint, no venue claimed. |
| 19 | `huang2026physrfworldjepa` | PhysRF-WorldJEPA: Transforming Heterogeneous Large Language Models int… | arXiv:2611.32113 (API: title/first author match) | Verified | arXiv:2611.32113; preprint. |
| 20 | `juvekar2018gazelle` | Gazelle: A Low Latency Framework for Secure Neural Network Inference | arXiv:1801.05507 (API: title/first author match) | Verified | USENIX Security 2018; arXiv:1801.05507 full version. |
| 21 | `kabir2026emf` | Encrypted Masked Modeling and Gated Fusion for privacy-preserving cont… | DOI (Crossref: title/first author match) | Verified | JVCIR 2026; DOI 10.1016/j.jvcir.2026.104846 (Crossref). |
| 22 | `keller2023homomorphicssl` | Homomorphic Self-Supervised Learning | arXiv | Verified | arXiv:2211.08282 (2022-11-15); TMLR 2023 confirmed via OpenAlex (Transactions on Machine Learning Research, OpenReview `tEKqQgbwbf`); an earlier NeurIPS 2022 SSL workshop version exists. 'Homomorphic' is algebraic, not HE—as the paper text states. |
| 23 | `kharoh2026jepaprivacy` | LeJEPA vs MAE Federated Privacy (ImageNette + MNIST) | GitHub | Verified | Repo `Kharoh/jepa-privacy` HTTP 200; README states 'LeJEPA vs MAE Federated Privacy (ImageNette + MNIST)', matching the bib title. |
| 24 | `kim2026wifijepa` | WiFi-JEPA: Self-supervised Learning for WiFi-CSI 3D Human Pose Estimat… | arXiv:2607.11064 (API: title/first author match) | Verified | arXiv:2607.11064; arXiv comment only lists page counts, no venue. The old note's claimed LNCS DOI was **not** independently verified and was removed. |
| 25 | `kim2025hecxr` | Privacy-Preserving Chest X-ray Classification in Latent Space with Hom… | arXiv:2506.15258 (API: title/first author match) | Verified | arXiv:2506.15258; preprint. |
| 26 | `kong2026hernnmpc` | Homomorphically encrypted neural network modeling and predictive contr… | DOI (Crossref: title/first author match) | Verified | Control Engineering Practice 2026; DOI 10.1016/j.conengprac.2026.106848 (Crossref). |
| 27 | `lecun2022path` | A Path Towards Autonomous Machine Intelligence | OpenReview | Verified | Standard LeCun 2022 position paper; OpenReview URL `BZ5a1r-kVsf` used by the work and by external citations; title/author match. OpenReview page itself is JS-gated in this session. |
| 28 | `liu2021zkcnn` | zkCNN: Zero Knowledge Proofs for Convolutional Neural Network Predicti… | DOI (Crossref: title/first author match) | Verified | CCS 2021; DOI 10.1145/3460120.3485379 (Crossref). |
| 29 | `maes2026lewm` | LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architectur… | arXiv | Verified | arXiv:2603.19312 (2026-03-13); NeurIPS 2026 poster 150076 (`neurips.cc/virtual/2026/loc/paris/poster/150076`), title/authors match. Code `lucas-maes/le-wm` commit `8edfeb3…` and HF dataset `quentinll/lewm-pusht` also checked. The old note's OpenReview ID (`kuiP90C6Mk`) was **not** independently confirmed and was removed. |
| 30 | `naoumi2026homomorphicwm` | Structured Latent Dynamics in Wireless CSI via Homomorphic World Model… | arXiv+DOI | Verified | arXiv:2603.20048 (comment: accepted at IEEE ICC 2026) and DOI 10.1109/ICC59461.2026.11587668 (Crossref: ICC 2026). |
| 31 | `nsoh2026hcztia` | Human-Centric Zero Trust Identity Architecture for the Fifth Industria… | DOI (Crossref: title/first author match) | Verified | Electronics 15(9):1878, 2026; DOI 10.3390/electronics15091878 (Crossref). |
| 32 | `pandey2025polygrace` | Polynomial Contrastive Learning for Privacy-Preserving Representation … | arXiv:2509.25205 (API: title/first author match) | Verified | arXiv:2509.25205; preprint, no venue claimed. |
| 33 | `pang2024bolt` | BOLT: Privacy-Preserving, Accurate and Efficient Inference for Transfo… | DOI | Verified; corrected | DOI 10.1109/SP54263.2024.00130 (IEEE S&P 2024; Crossref). **Corrected:** 'Thomas H. Schneider'→'Thomas Schneider' (Crossref). |
| 34 | `parameshwaran2026dwm` | Dynamic Watermarking and Action-Conditioned Latent Dynamics for Secure… | arXiv:2611.07403 (API: title/first author match) | Verified | arXiv:2611.07403; preprint (arXiv comment: submitted to ACC 2027). |
| 35 | `park2025powerformer` | Powerformer: Efficient and High-Accuracy Privacy-Preserving Language M… | DOI (Crossref: title/first author match) | Verified | ACL 2025; DOI 10.18653/v1/2025.acl-long.543 (Crossref). |
| 36 | `pratapa2024genomic` | Privacy Preserving Genomic Data Imputation using Autoencoders | DOI (Crossref: title/first author match) | Verified | Procedia Computer Science 2024; DOI 10.1016/j.procs.2024.09.669 (Crossref). |
| 37 | `riad2025byolprivacy` | Privacy-Preserving Self-Supervised Learning for Secure Image Processin… | DOI (Crossref: title/first author match) | Verified; flag | COMPSAC 2025; DOI 10.1109/COMPSAC65507.2025.00146 (Crossref). **Author-name flag:** Crossref lists 'Kamrul Islam Riad'; bib keeps 'Abm Kamrul Islam Riad' (would re-sort from A to K and renumber [38]+ if changed). |
| 38 | `riano2026worldlies` | When the World Lies: Backdoor Attacks on Latent World Models for Downs… | arXiv:2609.15781 (API: title/first author match) | Verified | arXiv:2609.15781; preprint. |
| 39 | `shaaban2026jepaprune` | Prune the Leaky Neurons: Mitigating Private Data Leakage in Fine-Tuned… | arXiv:2610.22792 (API: title/first author match) | Verified | arXiv:2610.22792; preprint. |
| 40 | `suh2025rerl` | Relative Entropy Regularized Reinforcement Learning for Efficient Encr… | arXiv+DOI | Verified | arXiv:2506.12358 (journal ref IEEE Control Systems Letters, June 2025) and DOI 10.1109/LCSYS.2025.3578573 (Crossref). |
| 41 | `thorben2026sevensteps` | 7steps: Mobile PWA with encrypted on-device H-JEPA | GitHub | Verified | Repo `ThorbenSpankas/7steps-app` HTTP 200 ('7steps Mobile PWA (encrypted on-device H-JEPA)'); author handle matches. Technical claims are taken from the repo description; no independent audit of the app. |
| 42 | `tian2026roundtrip` | A Plan or an Adversarial Example? A Round-Trip Check for Latent World … | arXiv:2611.27124 (API: title/first author match) | Verified | arXiv:2611.27124; preprint. |
| 43 | `wang2024cipherformer` | CipherFormer: Efficient Transformer Private Inference with Low Round C… | arXiv+DOI | Verified | arXiv:2403.16860 and DOI 10.1109/CSCWD61410.2024.10580655 (CSCWD 2024, pp. 3054–3059; Crossref). |
| 44 | `xu2025blb` | Breaking the Layer Barrier: Remodeling Private Transformer Inference w… | arXiv:2508.19525 (API: title/first author match) | Verified | USENIX Security 2025; arXiv:2508.19525 (comment 'USENIX Security 2025'). |
| 45 | `yxh2025ijepainversion` | I-JEPA Inversion Attacks | GitHub | Verified | Repo `YXlh-64/I-JEPA-Inversion-Attacks` HTTP 200 ('privacy attacks against I-JEPA in PyTorch'). The old note's claim that an included PDF is another paper (arXiv:2412.10448) was **not** independently checked and was removed; the repo is cited only as code. |
| 46 | `zeng2023mpcvit` | MPCViT: Searching for Accurate and Efficient MPC-Friendly Vision Trans… | arXiv+DOI | Verified; corrected | DOI 10.1109/ICCV51070.2023.00466 (ICCV 2023; Crossref) and arXiv:2211.13955 (comment 'Accepted by ICCV 2023'). **Corrected:** year 2022→2023; author order 'Tan Jin'→'Jin Tan' (Crossref/arXiv: Jin Tan). |
| 47 | `zhang2026cipherflow` | CipherFlow: Compiling AI Programs for Efficient Cryptographically Secu… | arXiv | Verified | arXiv:2611.01450 (2026-11-01), arXiv comment 'Accepted at NeurIPS 2026'; NeurIPS 2026 poster 155825 (`neurips.cc/virtual/2026/loc/atlanta/poster/155825`), authors Hedong Zhang, Mengxin Zheng, Qian Lou match. |
| 48 | `zhang2025nexus` | Secure Transformer Inference Made Non-interactive | DOI (Crossref: title/first author match) | Verified | NDSS 2025; DOI 10.14722/ndss.2025.230868 (Crossref). |
| 49 | `zhang2026moai` | MOAI: Module-Optimizing Architecture for non-interactive secure transf… | arXiv | Verified | arXiv:2611.13641 (2026-11-09), arXiv comment 'ICLR 2026'; ICLR 2026 status also listed on OpenReview forum `qJn4HtTzhH` (via search/aggregator; OpenReview blocked direct fetch). Authors match. |

## 5. Entries needing author attention (flags, not errors)

These are real works; the flags concern bibliographic convention or camera-ready metadata.
None changes the paper's claims, and none was changed unilaterally where it would move a
reference number.

1. **`riad2025byolprivacy` — author name (numbering-sensitive).** Crossref lists the first
   author as **Kamrul Islam Riad**; the bib has **Abm Kamrul Islam Riad** (as in the
   COMPSAC listing we first recorded; "ABM" may be a name prefix). Changing the first token
   would move the entry from A to K and renumber [38]–[49]. Retained as-is; verify against
   the camera-ready author list.
2. **`chen2026vljepa` — author list.** The ICLR 2026 virtual page lists 9 authors
   (Delong Chen, Mustafa Shukor, Théo Moutakanni, Willy Chung, Lei Yu, Tejaswi Kasarla,
   Allen Bolourchi, Yann LeCun, Pascale Fung), whereas arXiv v2 and HAL list 10 authors
   (including Jade Yu and Yejin Bang). The bib follows the arXiv v2/HAL list. **Action:**
   check the ICLR camera-ready and update before submission if needed. (Sort order is
   unaffected: first author is unchanged.)
3. **`maes2026lewm` — OpenReview ID.** The old note claimed "NeurIPS 2026 poster (OpenReview
   `kuiP90C6Mk`)". NeurIPS 2026 venue and poster were verified directly on the NeurIPS
   virtual site (poster 150076); the specific OpenReview ID was **not** independently
   confirmed and was removed. No error in the reference itself.
4. **`kim2026wifijepa` — LNCS claim removed.** The old note mentioned a Springer LNCS 2026
   DOI. The arXiv record (2607.11064) has no journal reference/venue in its comment, and
   the claimed LNCS DOI could not be independently verified; the reference now cites the
   arXiv preprint only. If the author has the LNCS DOI, add it as `doi` + `booktitle` once
   confirmed.
5. **`yxh2025ijepainversion` — included-PDF caveat removed.** The old note said the
   repository's included PDF is a different paper (arXiv:2412.10448). The repository itself
   is real and matches its cited purpose (I-JEPA inversion attacks); the PDF detail was not
   independently verified and was removed. The paper cites it only as a code example of
   inversion attacks.
6. **ePrint IDs in old notes.** `note` fields cited ePrint 2016/421 (CKKS), 2022/915
   (OpenFHE), 2021/673 (zkCNN), 2024/136 (NEXUS), 2024/1429 (PowerFormer). These editorial
   annotations were removed. The OpenFHE ePrint 2022/915 page was checked (23 authors match
   the bib); the other ePrint numbers were not independently re-fetched. Their core
   identifiers (DOI and/or arXiv) were verified. If ePrint links are wanted in the
   bibliography, re-check and add them deliberately as a separate field.
7. **`assran2023ijepa` — arXiv comment vs. venue.** The arXiv comment field says
   "2023 IEEE/CVF International Conference on Computer Vision" (ICCV), but the DOI
   (10.1109/CVPR52729.2023.01499), Crossref container, pages 15619–15629 and the CVF
   proceedings all identify **CVPR 2023**. The bib cites CVPR; this is correct. (The old
   note documented this discrepancy; it was removed.)
8. **`wang2026netjepa` — citation key.** The key says `wang2026netjepa`, but the authors are
   Archisman Dhar and Kritik Gupta. This is only an internal key; the printed reference is
   correct. Retained to keep citation numbering unchanged.
9. **`parameshwaran2026dwm`** is a preprint (arXiv comment says "Submitted to ACC 2027");
   the bib correctly cites it as arXiv, not as an accepted venue.
10. **Preprints without venue claims:** V-JEPA 2, LeJEPA, Holaza et al., Pandey, Kim et al.
    (HE CXR), Kim et al. (WiFi-JEPA), Huang et al., Shaaban et al., Bhosikar et al., Riano
    et al., Tian et al., Comi et al., Parameshwaran et al. — all are cited as preprints,
    which matches their current arXiv records. (V-JEPA 2 is a 2025 technical report with no
    formal venue verified; the paper cites it as a preprint.)

## 6. Suggested deletions or replacements

**None required.** All 49 entries are real, cited and appropriately classified; deleting
any would require rewriting the associated text claim. The five GitHub/spec citations
(`bakhta2026lensemble`, `wang2026netjepa`, `thorben2026sevensteps`,

`kharoh2026jepaprivacy`, `yxh2025ijepainversion`) are non-peer-reviewed project artifacts.
They are used only as documented near-misses/"privacy-adjacent or security" examples (the
paper does not rest its firstness claim on them), and the BibTeX labels them as GitHub
repositories/model cards/spec corpus. Recommendation: keep them as-is; if a reviewer
objects to non-peer-reviewed citations, the two most citable (Lensemble, Net-JEPA) have
associated specs/model cards, and the others could be moved to a footnote or a code-artifact
table without affecting the argument. No change was made.

## 7. Corrected BibTeX (applied)

Only these entries differ materially from the prior metadata; everything else kept its
title/authors/year/venue/identifiers.

```bibtex
@inproceedings{zeng2023mpcvit,
  author = {Wenxuan Zeng and Meng Li and Wenjie Xiong and Tong Tong and Wen-Jie Lu and Jin Tan and Runsheng Wang and Ru Huang},
  title = {{MPCViT: Searching for Accurate and Efficient MPC-Friendly Vision Transformer with Heterogeneous Attention}},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year = {2023},
  doi = {10.1109/ICCV51070.2023.00466},
  eprint = {2211.13955},
  url = {https://arxiv.org/abs/2211.13955},
}
```
*Changes: year 2022→2023; "Tan Jin"→"Jin Tan" (arXiv/Crossref: Jin Tan).*

```bibtex
@inproceedings{pang2024bolt,
  author = {Qi Pang and Jinhao Zhu and Helen Möllering and Wenting Zheng and Thomas Schneider},
  ...
}
```
*Change: "Thomas H. Schneider"→"Thomas Schneider" (Crossref).*

```bibtex
@inproceedings{chen2026vljepa,
  author = {Delong Chen and Mustafa Shukor and Theo Moutakanni and ...},
  ...
}
```
*Change: "Théo"→"Theo" (arXiv/HAL); see flag §5.2 for the ICLR author-list difference.*

```bibtex
@inproceedings{dowlin2016cryptonets,
  author = {Ran Gilad-Bachrach and Nathan Dowlin and Kim Laine and Kristin Lauter and Michael Naehrig and John Wernsing},
  ...
}
```
*Change: author order set to the PMLR v48 order (Gilad-Bachrach first). Reference number
[16] is unchanged because the entry still sorts between Dhar [15] and Hao [17]; the printed
citation now reads "Gilad-Bachrach et al."*

**Not applied (would change reference numbering):** the Riad first-name convention (§5.1).
If the author prefers, apply it at the next revision and regenerate the bibliography and
reference order.

## 8. Limitations of this audit

- Verification was online on 16 December 2026; arXiv/Crossref/venue records can change
  (camera-ready author lists, proceedings pages). Preprints may acquire venues later.
- OpenReview pages are JS-gated for direct fetching in this environment; ICLR/NeurIPS
  acceptance for 2026 papers was confirmed via venue virtual pages, arXiv comments, and
  (for MOAI/VL-JEPA) OpenReview IDs surfaced by search, not by a direct logged-in
  OpenReview API check.
- The audit confirms **existence, identity and metadata**, not the scientific correctness
  of the cited systems or the characterisations in the related-work text. Those rely on
  the companion analysis (`research/related_work.md`, `research/novelty_audit.md`) and were
  only spot-checked.
- The underlying novelty search cutoff remains 15 December 2026; this audit does not
  replace a fresh novelty search before publication.
- The audit report itself is a companion document; it adds no bibliography entries and
  does not change citation numbering.
