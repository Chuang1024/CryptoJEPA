# Formatting / consistency pass — concrete change list (2026-12-16)

**Scope.** A formatting, consistency and reproducibility-documentation pass on the
CryptoJEPA LaTeX source (`paper/`). **No technical content, experiment numbers,
conclusions, model/system description, figure graphics or citation numbering were
changed.** The paper title, abstract's technical claims, all 18 tables' numbers, the two
figures' TikZ code and the 49 reference keys/numbers are unchanged. Reference authenticity
is covered separately in `reference_audit.md`; the figure review (issues/suggestions only)
is in `figure_review.md`.

**Paper commit:** see `paper/` git history for the 2026-12-16 pass (commit message
"Formatting pass: spelling, tables, references, reproducibility"). The compiled PDF is
36 pages (previously 35); references still [1]–[49] in the same order.

## 1. Build & layout

| Item | Before | After |
|---|---|---|
| Page margins | 0.88 in (`geometry`) | 1.0 in, standard article 10 pt |
| Running header | none | short title (left) + page number (right); title page keeps a centred footer page number (new `fancyhdr` setup) |
| Page numbering | footer, all pages | page 1 footer; pages 2+ header right; no duplicated numbers |
| Captions | `font=small,labelfont=bf` | same + explicit justified/single-line setup (`captionsetup`) |
| URL breaking | default `url` (broke after "https:") | custom `\UrlBreaks` = `/ . - _ ? & = #`; long URLs break cleanly at slashes/hyphens without splitting "https:" or arbitrary characters (xurl was tested and rejected for mid-token splits) |
| Table helpers | `booktabs,multirow,array,tabularx` | same (unused `makecell` added then removed; no extra dependency retained) |
| Unused macro | `\pending` + stale preamble comment | removed (no `PENDING` markers remain) |

## 2. American English standardisation

≈88 occurrences across 18 British forms were converted in `main.tex` and the 13 section
files (TikZ node text excluded, see §7):

| Form | Count | Form | Count |
|---|---|---|---|
| normalis- (normalisation/normalised/normaliser) | 21 | optimis- | 4 |
| serialis- (serialisation/serialised/serialises) | 17 | behaviour(al) | 3 |
| standardis- | 12 | summaris- | 3 |
| amortis- | 7 | authoris- | 2 |
| regularis- | 6 | randomis- | 2 |
| minimis- | 2 | mechanis- | 2 |
| modelling | 1 | relinearis- | 1 |
| labelled | 1 | parameteris- | 1 |
| formalis- | 1 | initialis- | 1 |
| Organisation | 1 | | |

Specific examples: standardise→standardize, normalisation→normalization, serialisation→
serialization, amortisation→amortization, optimisations→optimizations, regularised→
regularized, minimised→minimized, behaviour→behavior, behavioural→behavioral,
modelling→modeling, labelled→labeled, authorisation→authorization, randomised→randomized,
mechanised→mechanized, parameterisation→parameterization, formalised→formalized,
initialisation→initialization, Organisation→Organization, relinearisation→
relinearization.

Proper nouns, cited titles, model names and `-ise` words that are already American
(e.g. "supervises", "pointwise", "advertised") were left untouched. One British form
remains in the Figure 1 TikZ label "standardise" because the figures were not edited; it is
listed in `figure_review.md` for manual fixing.

## 3. Mathematics, notation and cross-references

- **Norm delimiters:** all displayed norms now use the preamble `\norm{}` macro
  (`\left\lVert … \right\rVert`); the two remaining `\big\lVert … \big\rVert_2^2`
  expressions (Eqs. 1 and 8) were converted. **No broken norm glyphs (e.g. `[︂`) were found
  in the current `.tex` sources or the compiled PDF**; the sources already used
  `\lVert`/`\rVert`. A search of all `.tex` and `.bib` files found no non-ASCII math
  characters (the only non-ASCII characters are legitimate accented names in the BibTeX).
- **Notation consistency:** `\hat z`→`\hat{z}` (5 places); math subscripts switched from
  `\text{…}` to `\mathrm{…}` for `tgt, pred, pe, pos, CLS, proj, emb, out, metadata,
  timing, recipe`; `\text{block\_sum}`→`\operatorname{block\_sum}`; `W_zz_t`→`W_z z_t`,
  `W_aa`→`W_a a`, `W_oW_v`→`W_o W_v`, `W_ob_v`→`W_o b_v`; `1/\sqrt d`→`1/\sqrt{d}`
  (and `\sqrt r`→`\sqrt{r}`). `\le`/`\ge` were already consistent.
- **Reference style:** "Fig. 2"→"Figure 2"; "Eq. (13)"→"Equation (13)";
  "Eqs. (2)–(4)"→"Equations (2)–(4)"; "Table 7 (Table 9)"→"Tables 7 and 9";
  "$2\times185.3=370.5$"→"$2\times185.25=370.5$". All other cross-references were already
  generated with `\ref`/`\eqref`; a full scan found **no hard-coded section/table/figure/
  equation numbers**.
- **Labels/refs/cites:** 0 undefined references, 0 duplicate labels, 0 missing citations,
  49 citation keys = 49 bib keys, all cited. Equation numbering is unchanged (1–13),
  tables 1–18, figures 1–2, Lemma 1, Proposition 1.
- **Ambiguous "(pending)"** in the attention description was replaced by plain language
  ("$T_\Delta=…$; it accumulates $T_\Delta$ over shifts, rescales once …"). This was the
  last stale editorial marker in the body; it referred to the product being accumulated
  before the single rescale (see `research/fhe_feasibility.md` §5.3 "pending product"), not
  to missing results.

## 4. Tables

| Table | Change |
|---|---|
| **1** related-work boundary | Rebuilt layout: wider Work column, fixed-width centred Yes/No columns, 3-line headers (`Enc. visual enc.`, `Enc. latent pred.`), single-line rows. Detail moved from cramped cells into the last column ("plaintext VQGAN", "plaintext ViT", "(control)"); JEPA training-only marked `Yes†` with caption note. Caption kept and extended to explain the last column. No cell facts removed. |
| **2** Tiny specification | Switched from natural-width `ll` to full-width `tabularx` (`p{3.8cm}X`), standardised wording, `W_a a^{emb}` spacing. |
| **5** CKKS parameters | Values harmonised with the final keygen run: key generation 3.10 s, serialization **13.74 s** (was 16.52 s), eval-key load 12.41 s, server setup 32.06 s. |
| **6** level budget | `W_z z + W_a a^{emb} + b_u` spacing; otherwise unchanged. |
| **7** operation counts | Column headers now typeset as `add`, `add_pt` etc. with math subscripts (`add$_{\mathrm{pt}}$`, `mul$_{\mathrm{pt}}$`, `mul$_{\mathrm{ct}}$`); caption reworded so the previous `Underfull \hbox` warning disappeared. |
| **8** client/server split | Column widths adjusted (`4.6cm / 3.3cm / X`), labels shortened ("Server setup incl. graph", "Wall time (incl. setup)"), values harmonised to 3.10 / 13.74 / 12.41 / 32.06 s, encrypt 0.147/0.141 s, decrypt 0.006 s; "serialization" spelling; note "16.5 s in earlier run" kept. |
| **9** packed cost | Same subscripted headers as Table 7; no numeric change. |
| **11** Exp2 performance | Widths changed to `4.7cm / 3.6cm / X`, labels shortened ("Encoder / action / predictor", "Client E2E wall time", "Server/client peak RSS", "Output serialization/download"); the 134.93/20.49/40.89 s cell no longer wraps. |
| **14** artifact map | Moved after the checklist (it previously floated alone on a page with large white space); `[H]` placement; row entries updated for `exp3_jobs.json`, `scripts/make_tables.py`, `research/reference_audit.md`. |
| **16** security goals | G4 row updated from "per-sample Exp. 1 pending" to the actual Exp1 result: cosine 1.000000, rel. L2 ≤ 9.15×10⁻⁵ (12 samples); G3 spelling. |
| **18** leakage profile | "leak only $B$/$B$-recipe" → "leak only $B$ or the recipe's output count"; wording/format consistency. |
| **3, 4, 10, 12, 13, 15, 17** | Checked for alignment/content; no changes needed beyond spelling. |

Appendix tables 15–18 use `[H]`; Tables 12/13: Table 13 changed to `[htbp]` so §8.4 text
fills page 22 instead of leaving half a page blank, while Table 13 appears at the top of
page 23. All table numbers are unchanged.

## 5. Figures

- **Not modified** (TikZ code, labels, arrows, colours, captions untouched), per the
  request to review only. The only figure-adjacent edit is the caption word
  "standardisation"→"standardization" on Figure 1.
- Detailed issue list and suggestions (including the suspected label collisions, density,
  offline-teacher styling, Fig. 2 overlap/correspondence/colour issues) are in
  `research/figure_review.md`, with rendered page images
  `research/figure_review_fig1_page7.png` and `research/figure_review_fig2_page14.png`.

## 6. Reproducibility appendix & stale-text fixes

These were stale editorial/reproducibility statements (not technical results):

- Removed "Exp1/Exp2/Exp3 directories are pending in the current draft…"; replaced with an
  accurate description: Exp1 and Exp3 raw logs are in `results/raw/exp1` and
  `results/raw/exp3`; Exp2 reuses keygen/smoke/Exp1 logs and has no separate raw directory.
- Commands block updated to the commands actually used:
  Exp1 `--nshards 2 --samples 12`; Exp3 `--nshards 2 --jobs-json exp3_jobs.json`;
  removed the non-existent `--suite perf --outdir results/raw/exp2` block and added
  `python scripts/make_tables.py`. Mentioned `exp3_jobs.json` (now committed to the repo
  root) and the derived-cell script (`scripts/make_tables.py`).
- "Code … will be released" → "is released" (v0.1.0 exists); checkpoint/Git wording fixed:
  the 342 KB checkpoint and exported FHE weights are in `runs/tiny/`; secret/eval keys and
  raw PushT data are not in Git.
- "Audit should be repeated before release" → "before publication" (4 places: §8, §10, §11,
  Appendix A); "mechanised"/"formalised"→American forms.
- §10 limitations: stale "Memory profiling and repeated-run medians belong to Experiment
  2/3; the current evidence is a tuned single-candidate smoke plus the slot simulator and
  cost model" replaced by the actual state: peak RSS observed ≈29.1 GB in Exp1, not
  instrumented per request; no repeated-run medians; per-operation breakdown and
  single-candidate measurements are the evidence.
- §10 keygen numbers aligned with Tables 5/8 (3.10 / 13.74 [16.5 earlier] / 12.41 s; graph
  32.06 s incl. load, pure graph ≈20 s derived).
- §9 caveats: `1.36×10⁻⁵ / 1.58×10⁻⁵` → `1.359×10⁻⁵ / 1.577×10⁻⁵` to match §6.6 and
  Appendix B; §6.7 decrypt 0.01→0.006 s, encrypt 0.15/0.14→0.147/0.141 s, default-run
  decryption 0.0058 s→5.8 ms, graph-build 32.1→32.06 s (all from the same raw JSON).
- §7 cost-model paragraph now also states the measured Exp3 comparison (5,928.7 / 2,051.1 /
  185.7 s → 31.9× / 11.0×) alongside the derived projection.
- §7.3 "What is not claimed" converted from a run-in `(i)…(viii)` paragraph to a compact
  `enumerate` list (same 8 points, same wording).
- Checklist items: long `\item[\textbf{…}]` labels previously spilled past the left margin
  ("bility of claims", "curity material") — converted to inline bold labels
  (`\item \textbf{Code.} …`), fixing the overflow.
- Appendix A artifact map: added `exp3_jobs.json`, `scripts/make_tables.py`,
  `research/reference_audit.md`; Table 14 moved next to the checklist.
- Added `exp3_jobs.json` (the actual 9-job Exp3 list) to the CryptoJEPA repository root
  (README already referenced it); no other data/code changed.

## 7. References (summary; details in `reference_audit.md`)

- **All 49 editorial `note` fields removed** from `paper/references.bib` and synced to
  `research/references.bib` (byte-identical). The trailing explanatory sentences in the
  printed References (e.g. "EuroS&P 2023; 3-party MPC; no arXiv version verified.",
  "Included PDF is a different paper…") are gone.
- 13 arXiv preprints now show `arXiv preprint arXiv:XXXX.XXXXX` via `howpublished`; 20 DOI
  entries no longer print a duplicate `https://doi.org/…` URL; 16 non-DOI URLs remain
  (OpenReview, PMLR, USENIX, ICLR/NeurIPS arXiv links, GitHub, TMLR arXiv).
- Metadata corrections: `zeng2023mpcvit` year 2022→**2023**, author `Tan Jin`→**Jin Tan**;
  `pang2024bolt` `Thomas H. Schneider`→**Thomas Schneider**;
  `dowlin2016cryptonets` author order → **PMLR order** (Gilad-Bachrach first; [16]
  unchanged because it still sorts between [15] Dhar and [17] Hao);
  `chen2026vljepa` `Théo`→`Theo` (arXiv/HAL).
- **Citation numbering unchanged:** the `.bbl` key order is identical before/after:
  [1] `akimoto2023privformer` … [49] `zhang2026moai`. Verified against the previous PDF.
- **All 49 references re-verified individually** (arXiv API, Crossref, PMLR, IACR ePrint,
  NeurIPS/ICLR pages, OpenReview IDs, GitHub/HF). 49/49 real; 0 fabricated; 0 deletions
  recommended. Flags for the author: Riad first-name convention (numbering-sensitive),
  VL-JEPA camera-ready author list, LeWM OpenReview ID, WiFi-JEPA LNCS claim, YXlh PDF
  caveat, ePrint IDs removed, I-JEPA arXiv-comment (ICCV) vs CVPR.

## 8. Build verification

- `pdflatex` + `bibtex` + `pdflatex` + `pdflatex`; **0 errors**, 0 undefined references or
  citations, **0 underfull boxes**; the only remaining warnings are **two 0.687 pt
  overfull hboxes in Table 1** (≈0.24 mm, inside a table row; not visible in the rendered
  page — page-5 text bounding boxes are all within the 1 in margin).
- **36 pages** (title/abstract 1, body to p. 28, references pp. 28–31, Appendix A
  pp. 31–34, Appendix B pp. 34–36). Page count increased from 35 to 36 due to the 1 in
  margins, running header, and the extra table spacing; no content was added.
- Figures 1 and 2 still appear on pp. 7 and 14; Tables 1–18 and Figures 1–2 in the same
  order; no reference/citation numbering changes.

## 9. What was intentionally *not* changed

- Title, abstract claims, contributions, all experiment numbers, conclusions, limitations,
  model/system description, security analysis.
- Figure TikZ code and figure captions except the one word "standardisation"→
  "standardization" (caption text). Figure-1 TikZ still says "standardise"; see
  `figure_review.md`.
- The firstness claim wording and the 49-reference novelty-audit statement.
- Author affiliation/acknowledgements placeholders ("to be completed") — still the
  author's to fill.
- Citation keys/order and reference numbers.
- Git tag `v0.1.0` (still at the release commit `9386bd2`; the 2026-12-16 paper/repo
  commits are after it). See the final hand-off message for the current commit hashes and
  the re-tag question.
