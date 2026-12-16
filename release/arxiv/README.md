# CryptoJEPA paper (Overleaf repo)

LaTeX source for **CryptoJEPA: First End-to-End FHE Inference for Action-Conditioned
JEPA World Models** (Tingchuang Zhang, December 2026). 36 pages including references and
appendices.

This directory is the Overleaf repository (`paper/`) and is also pushed to
`https://github.com/Chuang1024/CryptoJEPA` (branch `main`, `paper/` subtree in the
combined release). It compiles with `pdflatex` + `bibtex` (TeX Live 2025 tested) or
`latexmk`.

## Build

```bash
make            # latexmk -pdf main.tex (or see Makefile)
# or manually:
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

`main.pdf` is a local build and is git-ignored/regenerated; a compiled PDF is shipped in
`CryptoJEPA/release/arxiv/main.pdf` and the arXiv zip.

## Source conventions (2026-12-16 pass)

- American English throughout (frozen `modeling`, `normalization`, `serialization`,
  `standardization`, `behavior`, `optimization`, `regularization`, …).
- `natbib` + `plainnat`, numeric `[numbers,sort&compress]`; references are alphabetical
  by first author and numbered [1]–[49]. **Do not reorder or rename citation keys without
  re-running BibTeX and checking the attached-table numbering.** Reference numbering has
  been kept identical across all revisions; the exact mapping is in
  `CryptoJEPA/research/reference_audit.md`.
- Bibliographic entries carry no editorial `note` fields. arXiv preprints use
  `howpublished = {arXiv preprint arXiv:…}`; published papers print a DOI (no duplicate
  DOI URL); GitHub/OpenReview/PMLR/USENIX entries keep a URL.
- No `\pending{}` macro or placeholder markers remain. All tables are filled from raw logs
  (Exp1–3); Experiment 4 is explicitly not run.
- Body margins 1 in; running header (short title left, page number right); title page
  keeps a centred footer page number.
- Math: norms use `\norm{…}`; subscripts use `\mathrm{…}`; equations (1)–(13), Tables 1–18,
  Figures 1–2, Lemma 1, Proposition 1.

## Structure

```
main.tex                      preamble, title/abstract, inputs, bibliography
sections/01_introduction.tex  motivation, contributions, scoped claim
sections/02_related_work.tex  JEPA, FHE/PPML, encrypted control, near misses + Table 1
sections/03_background.tex    CKKS/OpenFHE, LeWM/PushT, JEPA objective + Fig. 1
sections/04_threat_model.tex  parties, semi-honest adversary, goals, leakage, scope
sections/05_cryptojepa_tiny.tex  Tiny architecture, RMSNorm, teacher, training, results
sections/06_fhe_engine.tex    CKKS parameters, layout (Fig. 2), operators, levels, ops,
                              CKKS accuracy, client/server split
sections/07_packing.tex       Naive/Reuse/Packed, cost model, packed-is-single lemma
sections/08_experiments.tex   Exp1 correctness, Exp2 performance, Exp3 ablation,
                              Exp4 (not run), threats to validity
sections/09_security_analysis.tex  simulation argument, leakage, non-claims, comparison
sections/10_limitations.tex   model, training, systems, evaluation, security, future work
sections/11_conclusion.tex    conclusion
sections/12_reproducibility.tex  Appendix A: artifact map, env, seeds, commands, checklist
sections/13_appendix_tables.tex  Appendix B: LeWM validation, security goals, accuracy
                                 decomposition, leakage profile
references.bib                synced byte-for-byte with CryptoJEPA/research/references.bib
```

## Companion review documents (in `CryptoJEPA/research/`)

- `reference_audit.md` — per-reference authenticity audit of all 49 works (arXiv/Crossref/
  venue/GitHub checks; metadata corrections; flags; unchanged numbering).
- `figure_review.md` — issue list and suggestions for Figures 1–2 (figures were **not**
  edited; rendered pages saved beside it).
- `formatting_changes.md` — complete list of formatting/consistency fixes in this pass.
- `novelty_audit.md`, `related_work.md`, `refs_verified.csv`, `search_log.*` — novelty
  audit and literature boundary.
- `model_analysis.md`, `fhe_feasibility.md`, `operator_profile.csv`, `params_tiny.csv` —
  model/FHE analyses behind the paper's numbers.

## Number provenance (short)

- `results/raw/fhe_smoke_clean_omp8.json` — **tuned clean** single-candidate smoke
  (`OMP_NUM_THREADS=8`, separate client/server processes): 134.93 / 20.49 / 40.89 s,
  eval 196.31 s, wall 229.3 s; graph build 32.06 s; eval-key load 12.41 s; encrypt
  0.147 / 0.141 s; upload 60,828,838 B; download 1,051,099 B; FHE-vs-sim max abs
  `1.359e-5`, rel L2 `1.577e-5`, MSE `2.97e-11`, cosine 1.000000; levels 14/3/28.
- `results/raw/keygen.json` — key generation 3.10 s; serialization 13.74 s (16.5 s in the
  earlier standalone run).
- `results/raw/fhe_smoke_clean.json` — **default-threading clean** run on the same final
  weights: 228.67 / 36.10 / 55.52 s, eval 320.30 s, wall 362.82 s (1.63× slower; default
  OpenFHE threading oversubscribes the 16-vCPU cgroup quota); FHE-vs-sim max abs
  `1.339e-5`, rel L2 `1.600e-5`, MSE `3.06e-11`.
- `results/raw/fhe_smoke_norm.json` — earlier **contention** run on a previous
  `g_lr1e4` checkpoint: 237.07 / 34.58 / 56.20 s; accuracy `9.016e-6` max abs,
  `1.375e-5` rel L2, `1.22e-11` MSE. Used only as the "earlier checkpoint" accuracy row
  and stated as contention; not a performance result.
- `results/raw/exp1/` — 12-sample end-to-end correctness (cosine 1.000000, rel L2
  ≤ 9.15e-5, max abs ≤ 1.95e-4; E2E mean 183.5 s; observed RSS ≈29.1 GB).
- `results/raw/exp3/` — Naive/Reuse/Packed ablation (Packed direct at B=1…32; Reuse direct
  at B=2,4; Naive direct at B=2; remaining cells derived by `scripts/make_tables.py`;
  `exp3_jobs.json` is the explicit job list).
- `runs/tiny/` — Tiny checkpoint, `metrics.json` (0.4433 / 0.6969 etc.), exported
  `fhe_weights.npz`, `fhe_eval_samples.npz`, `fhe_ablation.npz`.
- `results/raw/lewm_repro.json` — official LeWM reproduction on native 224×224.
- `research/model_analysis.md`, `research/fhe_feasibility.md`, `research/*` and
  `.private/FACTS.md` — companion analyses and the verified-facts snapshot.

## Status and known open items

- Exp1–3 are complete and filled from raw logs; Exp4 (multi-step encrypted prediction) is
  not run and explicitly not claimed.
- Author affiliation, acknowledgements and funding text are still placeholders ("to be
  completed"); the `Artifact repository` footnote points at the v0.1.0 GitHub repo.
- Figure 1's TikZ label "standardise" and the Figure 1/2 layout issues are recorded in
  `figure_review.md` and were **not** edited in this pass.
- Git tag `v0.1.0` currently points at the 2026-12-15 release commit (`9386bd2`); the
  2026-12-16 formatting/reference-authentication commits are after it.
- Do not commit FHE keys or credentials (see `CryptoJEPA/AGENTS.md`).
