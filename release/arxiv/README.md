# CryptoJEPA paper — v0.2.0 arXiv source

**CryptoJEPA: Single-Step End-to-End FHE Latent Prediction for Action-Conditioned JEPA World Models**
Tingchuang Zhang, December 2026. 39 pages (23 pages of main text, references, 13 pages of appendices).

This directory is the v0.2.0 arXiv source package. It accompanies the code repository
`https://github.com/Chuang1024/CryptoJEPA` (v0.2.0 tag) and the Experiment 5 supplement in
`experiments/action_dependence/`.

## Files

- `main.tex` — paper entry point; `sections/` — 15 section files including the operator
  appendix body; `references.bib` — 49 verified references; `main.bbl` — compiled
  bibliography; `main.pdf` — compiled 39-page paper; `Makefile` — build convenience.

## Build

```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
# or simply: pdflatex main.tex twice with the included main.bbl
```

Tested with TeX Live 2025. All figures are TikZ; no external image files are required.
The build is clean (no undefined references, no overfull boxes).

## What this version is

- v4 style revision in the narrative style of LeWorldModel (Maes et al., arXiv:2603.19312):
  10 main sections; 6 main tables; redesigned Fig. 1–2 plus new Fig. 3 (Experiment 5);
  Appendices A–D; prose mean sentence length 20.7 words.
- Scoped claim: to the best of our knowledge, the first **single-step** end-to-end FHE
  latent-prediction implementation for an action-conditioned JEPA. The title deliberately
  avoids the broader "FHE inference for JEPA world models" reading; "first, not necessarily
  fastest" / "first-system claim, not a speed claim".
- Independent Experiment 5 next-action control: mean Δ = −0.00043 (95% CI [−0.00662,
  +0.00304]); we do not claim reliable next-action utilisation. The frozen LeWM teacher passes
  the same control (Δ = +0.0711).
- Experiment 3 is a packing/numerical-consistency test on one recorded action + 31 perturbed
  chunks (not 32 realised futures); direct versus-Reuse speedups are 1.35× (B=2) and 1.94×
  (B=4), with 11.0× at B=32 against an extrapolated Reuse baseline.
- Appendices: A reproducibility/artifact map; B additional tables (B.1 model/data, B.2 FHE,
  B.3 experiments, B.4 security); C FHE operator, training, and data details; D protocols,
  robustness, and extended limitations.

## Before an arXiv submission by the author

- Fill the author affiliation/contact in `main.tex` (footnote) and Acknowledgements in
  `sections/12_reproducibility.tex`; rebuild.
- Upload the revision/Experiment 5 package as arXiv ancillary files (the paper says these
  are provided as ancillary files). The repository's v0.1.0 release predates Experiment 5 and
  is scoped to Experiments 1–3; the v0.2.0 release package is the current artifact set.

## Provenance and scope

Every headline number is traceable to artifacts under `results/raw/`, `runs/tiny/`,
`research/`, or `experiments/action_dependence/`; see Appendix A. Claims are scoped to
single-step latent prediction with CryptoJEPA-Tiny; target encoder offline; semi-honest
two-party security only; 128-bit classical security, leveled CKKS without bootstrapping; no
encrypted planning, multi-step rollout, encrypted training, or malicious security.
