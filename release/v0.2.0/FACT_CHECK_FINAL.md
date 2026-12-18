# FACT_CHECK_FINAL — verification of `.work/paper_arxiv` (39-pp revision)

**Verified:** 2026-12-18, current `paper_arxiv` working tree (branch `arxiv-style`, dirty; 39-pp source).
**Method:** read all current `.tex` sections/appendices, `main.tex`, `main.aux`, raw FHE/Exp1/Exp3 JSON, training/action-control artifacts, and recomputed checks; no paper files modified.
**Bottom line:** the 22 earlier corrections are substantially fixed. Remaining items are mostly cross-reference/caption/wording defects plus a stale build and a not-yet-present artifact package. No new numeric drift found in the checked values.

---

## Action required

1. **PDF is stale and cross-references are unsettled — rebuild before packaging.**
   `main.pdf` / `main.log` are timestamped **00:01:59**; `sections/04_threat_model.tex` was modified **00:02:45**, after the build. `main.log` ends with **"LaTeX Warning: Label(s) may have changed. Rerun to get cross-references right."** Re-run the full `pdflatex → bibtex → pdflatex ×2` pipeline after all edits and confirm no rerun warning / undefined refs. (Current PDF is 39 pp and has the correct new title.)

2. **`sections/12_reproducibility.tex:128` — broken table range.**
   `Tables~\ref{tab:exp1}--\ref{tab:exp3-comp}` now renders **"Tables 16–14"** because appendices were reordered (`exp1`=16, `pack-cost`=17, `exp3-comp`=14). Replace with an explicit list: `Tables~\ref{tab:exp1}, \ref{tab:pack-cost}, and \ref{tab:exp3-comp}` (or rewrite the sentence). This is the only wrong table/figure range found.

3. **`sections/12_reproducibility.tex:5` and `:154` — "Experiments 1--4 artifacts".**
   Experiment 4 is not run, and the same section says so (`12:182`, `12:171-175`). Change both to **"Experiments 1--3 artifacts"** (with Experiment 4 explicitly not run).

4. **`sections/08_experiments.tex:21` and `sections/11_conclusion.tex:6` — "more than four orders of magnitude".**
   Against Tiny's relative L2 error `0.6446`: the **worst** Exp1 sample (`9.15e-5`) is **3.85 orders**; the **mean** (`4.62e-5`) is **4.14 orders**; the best (`2.75e-5`) is 4.37. `11:6` says "at most 9.2e-5 ... more than four orders", which is not true at that bound. Use **"about four orders of magnitude (4.1 on the mean; 3.9–4.4 across samples)"** or compare the mean explicitly; avoid "more than four" for the worst-case claim. Also in `11:6`, "the model's own error" should say "relative L2 error" to match the comparison.

5. **`sections/08_experiments.tex:69` — unsupported comparison claim.**
   "compare each packed prediction with its plaintext reference **and with the single-chunk FHE output**": raw `results/raw/exp3/summary.json` records only `accuracy_vs_plaintext`; `benchmarks/run_suite.py` compares against `ref_pred`; no single-chunk FHE output comparison is stored. Remove "and with the single-chunk FHE output" (or add the comparison/artifact). `07:40` and `15:10` correctly say plaintext-only.

6. **"96 active blocks" is semantically wrong where 32 are zero pads.**
   `04:34`, `06:121`/`06:124`, `07:12` ("96 active token blocks"), `07:43`, and Figure 2 caption (`06:320`) call all 96 blocks "active", but `06:121-123` correctly says 64 carry tokens and 32 are zero pads. Change to **"96 addressed/evaluated blocks (64 token-bearing + 32 zero pads)"**; in `07:12` especially, "96 active token blocks" is incorrect. The 75% occupancy and 12.5% unique-slot numbers are correct.

7. **Table-caption consistency (low severity, one-line fixes).**
   - `13:234` (Table 17): "Operation counts are derived from the **measured** component counts in `research/operator_profile.csv`" → **"simulated"**; Table 13 correctly calls them simulator counts (`operator_profile.csv` is the slot simulator).
   - `13:120` (Table 13): "measured packed counts are in Experiment 3" — Table 14 tabulates only rotations; point to `results/raw/exp3` or add the measured count row.
   - `13:45` (Table 9, G4): "tuned clean" → "tuned OMP=8" (keeps terminology consistent; "clean" remains only in source-key names).
   - `15:10` and `12:203` still use "smoke runs"/"keygen/smoke" in prose; main text consistently says "single-chunk benchmark". Optional cleanup (filenames may stay).
   - `05:71` says "169 of the remaining epochs were non-finite"; use **"169 of 240 (6 inf + 163 NaN)"** as in `10:10`, `14:20`, `15:27` (currently "remaining" = 169 of 179 after epoch 60, which is true but less clear).

8. **Release/artifact wording vs current files (packaging blocker if not completed).**
   `12:5` / `12:154` say the Experiment 5 supplement and revised tables/figures are in "the artifact package accompanying this paper"/"revision package". At verification time, `CryptoJEPA/release/` still contains only the **36-pp v0.1.0** arXiv package and zip; `release/arxiv/main.pdf` and the zip contain the old `09_security_analysis`/13-table layout, and neither includes `experiments/action_dependence/`. No revision zip was found under `D:\DSH\JEPA`. Ensure the submission package actually contains (a) the 39-pp source/PDF, (b) `experiments/action_dependence/` + scripts, and (c) the updated artifact map; otherwise soften to "will be included in the next tagged release." Also `paper_arxiv/README.md` is stale (36 pp, old title, old section/table structure) — update if it ships.

9. **Low-priority security wording: G6 vs harness metadata.**
   `04:20` (G6) and Table 9 (`13:47`) say only sizes, B, recipe, timing and query count are exposed, but the prototype request header also carries `sample`/`dataset` tags (`04:17`; `04:47`; Table 11). Either add "plus harness sample/dataset identifiers" to G6 or state G6 is the intended deployment profile and the prototype additionally sends them (already says they should be removed).

10. **Optional firstness alignment.** Title/abstract/intro/conclusion are now scoped to **single-step** latent prediction, and `01:10` "Leveled fully homomorphic encryption (FHE)" is explicitly bounded at `01:170` ("here FHE means leveled CKKS without bootstrapping; 28-level hard bound"). One residual unqualified phrase is `02:28` ("An end-to-end encrypted JEPA inference pipeline ... is not [prior art]"); consider adding "single-step" for consistency. `01:24` bullet heading "Private JEPA inference, end to end" is immediately scoped in its body and is acceptable.

---

## Verified / OK

**Earlier corrections (all confirmed in current source):**
- `3.85×10^10` (with max finite `9.41×10^15` at epoch 73) in `14:20`; old `3.85×10^39` gone. Epoch 61 "essentially tied"; 6 inf (66–71) + 163 NaN (77–239) = 169/240 in `10:10`/`14:20`/`15:27`.
- Context-copy **0.7275 / 0.6341** in `05:79` and Table 2 (`05:94`); old 0.7267/0.6336 gone. Other model metrics, 19.0%, +0.063, 2.33×/3.91×, 48.6%, state-probe numbers unchanged and correct.
- Direct versus-Reuse speedups **1.35× at B=2, 1.94× at B=4**; B=32 **11.0× vs extrapolated Reuse** stated in `01:27`, `07:26`, `08:75/80/84`, `15:16`; no "only B=4" claim remains.
- Occupancy **12.5% unique token slots** in `06:121-123`, `10:17`, `15:33`; old 18.75% gone.
- Server setup: `32.06 s` includes `12.41 s` key load (`06:78`, `08:32`, `08:52`, `15:33`); no additive `12.41 + 32.06` claim remains.
- Exp1 wording: "same broad 10^-5–10^-4 regime ... synthetic inputs, though larger" (`08:18`); smoke is labeled synthetic in `04:55`, `06:392`, `08:29`, `13:56`.
- Positive control now says it "rules out test, target, or alignment failure, although it does not by itself isolate model size from training data or objective" (`08:113`); "small student model" causal claim is gone. "Not reliably attributable" in `10:7`.
- WeakPolicy unseeded / reset seeds not stored / allocator range 3072–3671 disclosed in `08:105`, `10:12`, `12:28-30`, `15:19`.
- 16 exported / 12 reported stated correctly (`05:75`, `08:7`, `15:10`); 32-chunk set = 1 recorded + 31 perturbed, not realized futures, everywhere checked.
- Earlier unlogged diagnostics omitted: Table 8 now contains only native-224 LeWM rows; 4.86 ms/5.2–9.7 ms and 32×32-upsample diagnostics are gone; `15:36` explicitly says those exploratory diagnostics are not retained and are omitted. `3.05e-7` simulator-vs-PyTorch row/claim is also gone.
- Title/PDF metadata/running header: **"CryptoJEPA: Single-Step End-to-End FHE Latent Prediction for Action-Conditioned JEPA World Models"**; abstract/contribution/conclusion scoped; "first, not necessarily fastest" not duplicated as a stronger claim ("first-system claim, not a speed claim" at `01:170`). No "fully homomorphic" overclaim remains (only the scoped "leveled fully homomorphic encryption (FHE)" at `01:10`).

**Numbers and tables checked against raw:**
- All requested numbers: Δ −0.00043 [−0.00662, +0.00304]; teacher +0.0711 [0.0618, 0.0806]; 61/80; median +0.00212; 79/80; 88.6%; 16,000 donors; 0 violations; 169/240; 82,368 vs 18,034,478; 196.31 s; 60.83 MB/1.05 MB; 6.0528 GB; 32.06 s; 507/16,064/6,144; 218.95×; 3.91×/2.33×; 12.5%; B≤32 — **all match** `runs/tiny`, `results/raw`, and `experiments/action_dependence`.
- New **Figure 3**: histogram bins/counts (10,8,20,20,12,7,1, then 1 outlier) and all annotations/CIs match `per_episode_metrics.csv`/`summary.json`/`robustness.json`; bars 0.387/0.386/0.492/0.096/0.167 and Δ values match. (One caption nuance: "teacher bars show the paired Δ CI [0.062,0.081]" — the figure has a textual Δ/CI annotation, not teacher error bars; optionally say "teacher annotation".)
- **Table mapping:** there are **17** numbered tables, not 18. `tab:split`/`tab:exp2` were merged into one Table 5, so the requested set spans Tables **8–17**: 8 lewm, 9 goals, 10 ckks-acc, 11 leakage, 12 probe, 13 ops, 14 exp3-comp, 15 tiny-spec, 16 exp1, 17 pack-cost. Values/captions checked and match raw; Table 1 Kong row is accurate ("HE; encrypted RNN dynamics in model-predictive control", E2E Yes).
- `6.05 GB` in prose vs `6.0528 GB` in Tables 3/10 and 15 is consistent rounding (6.0528 → 6.05); no conflict. If strict uniformity is wanted, define "6.0528 GB (≈6.05 GB)" once.
- Figure 1 fixes confirmed: "standardize", action conditioning uses `a^{emb}_t`, packed predictor, 60.83 MB/1.05 MB. Figure 2 shows 96 blocks/64 token-bearing/12.5% correctly; only the "active" wording and the candidate-0 wrap-to-unused-block-127 nuance in the caption remain optional polish.

**Claim boundaries:** Exp3 = one recorded + 31 perturbed chunks, not realized futures; no planning, multi-step, LeWM-scale FHE, malicious security, verifiability, action ranking, or reliable next-action use; target encoder offline; semi-honest; no B× wall-clock speedup; Exp4 not run. All confirmed in current text (residual only `02:28` wording and G6 above).
