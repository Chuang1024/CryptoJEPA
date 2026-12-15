# CryptoJEPA paper (Overleaf repo)

LaTeX source for **CryptoJEPA: Fully Homomorphic Inference for Joint-Embedding
Predictive Architectures** (Tingchuang Zhang, December 2026).

This checkout is the Overleaf repository at `paper/`. **Do not push from here**; the
lead handles the Overleaf update. The source compiles with `pdflatex` + `bibtex`
(TeX Live 2025 tested) or `latexmk`.

## Build

```bash
make            # latexmk -pdf main.tex (or see Makefile)
# or manually:
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

`main.pdf` is a local build and is git-ignored. The `paper/` directory also contains
`references.bib`, copied verbatim from `CryptoJEPA/research/references.bib` except for
escaping one underscore in a `note` field (DOI `..._20` -> `...\_20`) so that `plainnat`
compiles. All 49 bib keys are cited; no reference was added or removed.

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
references.bib                copied from CryptoJEPA/research/references.bib
```

## Pending placeholders

The `\pending{...}` macro (defined in `main.tex`) prints a red `[PENDING: tag]` so
unfinished measurements are easy to find. Tags used in the tables:

- `e1` — **Experiment 1** per-sample FHE-vs-plaintext correctness (12 rows + aggregate)
  in `sections/08_experiments.tex`, Table `tab:exp1`. Fill from
  `CryptoJEPA/results/raw/exp1` (`summary.json` / shard `client.jsonl`; compare FHE
  prediction against `ref_pred` in `runs/tiny/fhe_eval_samples.npz`). The exported
  sample file has 16 samples; the run reports 12 (per lead).
- `e2` — **Experiment 2** tuned clean single-candidate performance (setup, keygen,
  serialisation, eval-key load, graph build, encrypt, server stages, eval total,
  download, decrypt, wall, server/client peak RSS, packed B=32) in
  `sections/08_experiments.tex`, Table `tab:exp2`. Fill from
  `CryptoJEPA/results/raw/exp2`. Reference values from the tuned smoke are in
  `results/raw/fhe_smoke_clean_omp8.json` and Table `tab:split`.
- `e3` — **Experiment 3** Naive/Reuse/Packed ablation: end-to-end latency + speedup
  (Table `tab:exp3-lat`) and per-cell component latencies, upload/download bytes and
  rotations (Table `tab:exp3-comp`). Fill from `CryptoJEPA/results/raw/exp3`.
  `Source` columns are pre-filled per the agreed plan: Packed direct at
  `B=1,2,4,8,16,32`; Reuse direct at `B=2,4`; Naive direct at `B=2`; the remaining
  Naive/Reuse cells derived from measured components (linearity check).
- No pending values remain in the abstract, introduction, model, FHE-engine, packing,
  security or limitations sections except the explicitly qualitative pointer to
  Exp1--3. The only other TODO-like items are intentional: affiliation/acknowledgements
  placeholders, the GitHub URL placeholder (v0.1.0), and the statement that Exp4
  (multi-step) was not run.

After filling a table, delete the corresponding `% PENDING(...)` note in
`sections/08_experiments.tex` (if any) and run `make` to check that no red
`[PENDING: ...]` remains.

## Number provenance (short)

- `results/raw/fhe_smoke_clean_omp8.json` — **tuned clean** single-candidate smoke
  (`OMP_NUM_THREADS=8`, separate client/server processes): 134.93 / 20.49 / 40.89 s,
  eval 196.31 s, wall 229.3 s; graph build 32.1 s; eval-key load 12.4 s; encrypt
  0.15 / 0.14 s; upload 60,828,838 B; download 1,051,099 B; FHE-vs-sim max abs
  `1.359e-5`, rel L2 `1.577e-5`, MSE `2.97e-11`, cosine 1.000000; levels 14/3/28.
- `results/raw/fhe_smoke_clean.json` — **default-threading clean** run on the same
  final weights: 228.67 / 36.10 / 55.52 s, eval 320.30 s, wall 362.82 s (1.63x slower;
  default OpenFHE threading oversubscribes the 16-vCPU cgroup quota); FHE-vs-sim
  max abs `1.339e-5`, rel L2 `1.600e-5`, MSE `3.06e-11`.
- `results/raw/fhe_smoke_norm.json` — earlier **contention** run on a previous
  `g_lr1e4` checkpoint: 237.07 / 34.58 / 56.20 s; accuracy `9.016e-6` max abs,
  `1.375e-5` rel L2, `1.22e-11` MSE. Used only as the "earlier checkpoint" accuracy
  row and stated as contention; not a performance result.
- `runs/tiny/metrics.json` — Tiny latent/state-probe metrics (0.4433 / 0.6969 etc.).
- `results/raw/lewm_repro.json` — official LeWM reproduction on native 224.
- `research/model_analysis.md`, `research/fhe_feasibility.md`,
  `CryptoJEPA/research/*`, and `.private/FACTS.md` — companion analyses and the
  verified-facts snapshot; `research/operator_profile.csv` and `params_tiny.csv` give
  deterministic counts/parameter groups.
- `CryptoJEPA/data/collect.log`, `data/pusht_stats.json`, `scripts/collect_pusht.py`
  — data provenance/statistics (290 s, 600 episodes, 500/60/40, 30k/3k).

## Facts adjusted relative to the original brief (please review)

1. **Clean timing.** The brief said clean single-candidate timing was pending. The lead
   supplied the tuned clean run (`fhe_smoke_clean_omp8.json`): 196.31 s evaluation
   (134.93 / 20.49 / 40.89 s), 229.3 s wall; the default-threading clean run
   (`fhe_smoke_clean.json`) is 320.30 s. The paper uses **OMP=8 as the tuned clean
   configuration** and keeps the default-threading number as the conservative
   comparison. Per-op timings in Exp2 text come from the OMP=8 JSON.
2. **CKKS accuracy.** Primary accuracy is the tuned clean final-model run:
   `1.359e-5` max abs, `1.577e-5` rel L2, `2.97e-11` MSE, cosine 1.000000. The brief's
   `9.016e-6` / `1.375e-5` / `1.22e-11` values are the earlier `g_lr1e4` contention
   run and are retained as a clearly labelled secondary row. The default-threading
   clean final run (`1.339e-5`, `1.600e-5`, `3.06e-11`) is also listed.
3. **Exp1 sample count.** Brief: 16 held-out samples. Lead update: Exp1 will be
   **12-sample** correctness; the paper's Exp1 table has 12 rows + aggregate and says
   the exported file contains 16, of which 12 are reported.
4. **FHE host.** The brief's "128 vCPU" is the advertised host; the actual cgroup quota
   is **16 vCPU** (per `docs/design.md` and `fhe_feasibility.md`). The paper reports
   "128 vCPU advertised with a 16-vCPU cgroup quota".
5. **RMSNorm fit wording.** The brief's "fitted so sqrt(r) q(r) ~= 1 on [0.1,40]" and
   "q positive/decreasing/bounded on [0,80]" are not numerically accurate: the induced
   factor is 0.195 at r=0.1, 0.59 at r=1, 1.02 at r=4, 1.19 at r=10, 0.91 at r=30,
   1.23 at r=40, and 10.8 at r=80; q is positive and bounded on [0,80] (min ~0.164 at
   r~31.8, max ~1.21 at r=80) but decreases only to r~31.8 and then increases. The
   paper states the accurate behaviour and explains that the fit is deliberately broad,
   not a tight 1/sqrt(r) approximation. (Confirmed by `research/model_analysis.md` and
   `fhe_feasibility.md`.)
6. **Naive/Reuse communication.** The brief's "same 1 x and 1 action input ct as
   Reuse" was ambiguous. Code inspection (`src/client/client.py`,
   `src/server/server.py`) shows: Naive and Reuse upload 1 context ct + B action cts
   and download B output cts; Packed uploads 1 context + 1 packed action ct and
   downloads 1 output ct. The paper states this, and labels the B>1 byte figures as
   derived from the measured single-ct sizes.
7. **Validation split.** Reported Tiny metrics are validation metrics (checkpoint
   selection and reporting use the same 3,000 windows); no separate test split. The
   paper says so explicitly.
8. **Paper length.** Main text is ~25 pages at 10pt single-column with the full
   requested detail and tables; total ~34 pages including references and appendices.
   This exceeds the 10--14 page target because the brief asked for exhaustive FHE,
   security, limitation and reproducibility content. If a strict page limit is needed,
   the easiest cuts are: move Appendix B tables (LeWM validation, security goals,
   accuracy, leakage) back/out, move Figures 1--2 to Appendix B, trim Experiment 2
   table rows, and compress Sections 4, 9 and 10 (which overlap). Content is complete
   and every number is traceable.

## Notes

- No push to Overleaf was performed; CryptoJEPA/ was only read.
- `\pending{e1}` etc. are intentionally visible in red so the lead can find them.
- The abstract footnote and Appendix A contain the affiliation and GitHub URL
  placeholders.
- Do not commit FHE keys or credentials (see `CryptoJEPA/AGENTS.md`).
