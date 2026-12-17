# Proposed English LaTeX patch — insertion map

**Status:** prepared on a local branch/worktree only. **Nothing was applied to the online
Overleaf draft, pushed, submitted, or merged into the paper's `main`.** The current
Overleaf `main` remains `53f670b` (36 pp). The proposed patch is on local branch
`exp-action-evidence` (worktree `.work/paper_action`, HEAD `2239c97`), based on
`53f670b`. Preview build: `preview_action_control.pdf` (39 pp). Full unified diff:
`action_control_paper.diff` (10 files, ~+350/−137 lines). No references, citation keys,
figure code, table numbers or bibliographic entries were changed.

**How to use:** apply `action_control_paper.diff` (UTF-8 unified diff; `git apply --check`
verified against paper `main` = `53f670b`) in a copy of the paper repo (or copy hunks
manually in Overleaf). All `\ref`/`\eqref` labels are existing or new
(`sec:action-control`); no manual renumbering is needed. The only new section is §8.5
(old §8.5 Threats becomes §8.6). New page count in the preview is **39** (from 36; the
independent-control subsection is ~3 pp). Build has the same two pre-existing 0.687 pt
overfull boxes in Table 1 and no new warnings (0 undefined refs/cites, 0 underfull).

## Summary of what the patch does

1. **Adds Experiment 5 (§8.5): independent plaintext next-action control** on 80 new
   PushT episodes / 1,600 windows / 10 pre-registered donor seeds: primary
   $\Delta=\mathrm{MSE}(B)-\mathrm{MSE}(A)=-0.00043$ (95% CI $[-0.00662,+0.00304]$);
   MSE(A)=0.3866, MSE(B)=0.3861, context copy=0.4922; A/B prediction difference 0.0049
   MSE (cosine 0.9963); teacher positive control $\Delta=+0.0711$ (80/80 episodes).
   Reports the heavy-tailed outlier window, 61/80 positive episodes / median +0.00212 /
   trimmed mean, pilot, target RMS and the no-retraining/no-FHE/no-refit caveats.
2. **Narrows the firstness claim** (abstract, intro, conclusion) to "to the best of our
   knowledge, the first **single-step** end-to-end FHE latent-prediction implementation
   for an action-conditioned JEPA"; explicitly excludes encrypted planning, multi-step
   rollout and a LeWM-scale/FHE-LeWM model. Title is unchanged (see optional note below).
3. **Reframes Experiment 3** as a **packing and plaintext/ciphertext numerical-consistency
   test**: 1 recorded action + 31 perturbed actions, reference = plaintext model prediction
   for the same candidate, **not 32 realised futures**; "not a candidate-quality/ranking
   benchmark". Keeps B=4 1.94× direct measurement; explicitly states B=32 11.0× is versus
   an **extrapolated Reuse baseline** (Reuse direct only at B=2,4; Naive direct only at
   B=2); removes "scoring" language; says packing results do not show ranking/planning.
4. **Narrows model/action claims**: §5.6 no longer attributes the context-copy gain to the
   "action-conditioned predictor"; limitations/conclusion state we make no claim of
   reliable next-action utilisation, action ranking, counterfactual prediction or
   planning; the 19–21% gain over copy is described as non-specific to the exact next
   action. Adds an action-usage/counterfactual study to future work.
5. **Documents the new test set and reproducibility**: disjoint reset seeds 10000–10079
   (original 3072–3671), policy seed 424242, 10 donor seeds, bootstrap seed, frozen
   projection/α/checkpoint/LeWM hashes, one-command reproduction, gitignored raw data,
   artifact-map rows, and the `stable-worldmodel` commit discrepancy (`7b4c…` in the old
   script vs upstream `21446f1` used for the new test; full hash in
   `experiments/action_dependence/README.md`).

## Hunk-by-hunk placement (current draft = Overleaf `main`, 36 pp)

| File | Where in the current draft | Change | Overleaf action |
|---|---|---|---|
| `main.tex` | Abstract, one paragraph | Firstness → single-step; add independent-test gain (21.5%) and no reliable next-action result; "32 action-chunk candidates (one recorded and 31 perturbed in Experiment 3)"; final sentence adds "and an independent next-action control" | Replace the abstract paragraph |
| `sections/01_introduction.tex` | Firstness paragraph (~lines 54–60) | "single-step end-to-end FHE latent prediction for an action-conditioned JEPA"; "first single-step ... implementation" | Replace sentences |
| | Co-design paragraph "Third, JEPA-specific amortization" (~70) | "client that wants predicted latents for several candidate action chunks ..."; remove "scoring" | Replace 3 lines |
| | Contributions, bullet 1 | "First single-step end-to-end FHE latent prediction for an action-conditioned JEPA (scoped)"; explicit non-extension to planning/rollout/LeWM-scale | Replace bullet |
| | Contributions, bullet 2 | Add independent-test gain and no reliable next-action result | Append 4 lines |
| | Contributions, bullet 4 | Exp3 = one recorded + 31 perturbed; not 32 futures / no ranking | Replace bullet |
| | Contributions, bullet 5 | Add independent 80-episode plaintext control | Replace bullet |
| | Scope and non-claims | Add no reliable next-action/ranking/counterfactual claim and no "realised futures" claim | Replace paragraph opening |
| | Organization | Mention Exp. 5 next to Exp. 4 | Replace 1 line |
| `sections/02_related_work.tex` | Line ~28 | "multi-action scoring" → "multi-action prediction" | One word |
| `sections/05_cryptojepa_tiny.tex` | §5.5 Data and statistics, after FHE-sample sentence (~lines 205–212) | Packing/consistency set = not realised futures; add independent 80-episode test set description (disjoint; not used for training/selection/normalisation/projection/α/FHE) | Replace ~10 lines |
| | §5.6 Plaintext results, first paragraph (~lines 214–220) | Remove "showing that the action-conditioned predictor learns..."; say encoder+predictor path beats copy; point to §8.5 and state no reliable next-action effect | Replace 3 sentences |
| `sections/07_packing.tex` | §7.1 open (~lines 6–9) | "multi-action evaluation"; candidates may be recorded/perturbed/hypothetical; no assumption of realised futures or reliable ranking | Replace paragraph opening |
| | §7.1 cost model (~lines 57–63) | Note $B=32$ Naive/Reuse baselines are extrapolated (Reuse direct only at B=2,4; Naive at B=2) | Add clause |
| | §7.3 items (vi)/(vii) | "returns B predictions for B next-action chunks"; Exp3 = 1 recorded + 31 perturbed; no ranking/control claim | Replace 2 bullets |
| `sections/08_experiments.tex` | §8 intro (~lines 4–15) | Five experiments; Exp3 = packing/numerical-consistency; Exp5 = independent plaintext control; data description | Replace first paragraph |
| | §8.3 title and Protocol/Scope | Title "reuse, packing and numerical consistency"; Scope paragraph: 1 recorded + 31 perturbed, reference = plaintext model, not 32 futures, not ranking; no planning claim; point to §8.5 | Rename subsection; add Scope paragraph |
| | §8.3 Result | Explicit: B=32 11.0× is vs extrapolated Reuse; direct vs-Reuse = 1.94× at B=4 | Replace one sentence |
| | Table 12 caption (~line 162) | Note that B=32 versus-Reuse 11.0× is against the extrapolated Reuse baseline; direct versus-Reuse is 1.94× at B=4 | Append one sentence to caption |
| | §8.4 (~line 232) | "scores B≤32 one-step candidates" → "returns one next-latent prediction per candidate for B≤32 candidate action chunks; multi-action prediction, not planning" | Replace 2 sentences |
| | **NEW §8.5** before `\subsection{Threats to validity}` | "Experiment 5: independent next-action control (plaintext)": Question/protocol; Result (primary + heavy tail + prediction difference + teacher/pilot/target RMS); Interpretation | Insert ~80 lines; old §8.5 Threats automatically becomes §8.6 (label unchanged `sec:exp-validity`) |
| | §8.6 Threats to validity | Model/data split wording + independent test set qualification; no next-action/ranking/counterfactual claim | Replace 2 passages |
| `sections/09_security_analysis.tex` | Non-claims (~line 94) | "returns B one-step predictions ... does not plan, rank or roll out" | Replace 2 lines |
| `sections/10_limitations.tex` | Evaluation, data and scope paragraph (~lines 71–87) | Add independent test set scope (only Exp5; no model-quality test split); "multi-action prediction/packing, not planning/ranking"; add no reliable next-action utilisation + heavy-tail caveat; no claim of ranking/counterfactual | Replace ~15 lines |
| | Future work (v) (~lines 119–124) | Add dedicated held-out test split for model quality and action-usage/counterfactual/ranking study | Replace 1 sentence |
| `sections/11_conclusion.tex` | Opening paragraph | Firstness → single-step; scope excludes planning/rollout/LeWM-scale | Replace paragraph |
| | PushT results paragraph | Add independent-test 21.5%, no reliable next-action effect, outlier/median nuance, teacher positive control, non-specific gain interpretation | Replace ~10 lines |
| | Multi-action paragraph | Packing described as Exp3 numerical consistency; 1 recorded + 31 perturbed; B=32 11× vs extrapolated Reuse; B=4 1.94× direct | Replace ~15 lines |
| | Limitations paragraph | Add action-usage limitation, occasional extreme sensitivity, counterfactual evaluation as future work | Replace ~15 lines |
| `sections/12_reproducibility.tex` | Environment & compute (~lines 14–21) | `stable-worldmodel` commit `21446f1` + `7b4c…` discrepancy; Exp5 Windows/CPU env; no FHE/retraining | Replace ~6 lines |
| | Seeds and configuration (~lines 23–28) | Add Exp5 test/policy/donor/bootstrap seeds; pilot exclusion; "not realised futures" for Exp3 perturbations | Replace ~8 lines |
| | Commands block (~lines 96–106) | Exp3 comment; add `python experiments/action_dependence/run_all.py --config ...formal.json` | Insert 3 lines + comment change |
| | Paragraph after commands (~lines 107–124) | Exp5 environment/regeneration/raw-gitignore/pilot notes | Append ~12 lines |
| | Raw logs and traceability (~lines 125–140) | Exp5 files, raw dir, one-command traceability | Append ~8 lines |
| | Checklist | Data item (regenerated test set); Reproducibility item (Exp5); Honest limits item (no reliable next-action effect, no ranking/counterfactual) | Edit 3 items |
| | Table 14 caption + rows | Exp4 not run; Exp5 under `experiments/action_dependence/`; fhe_ablation = packing/consistency; new Exp5 artifact row | Edit caption; replace 1 row; add 1 row |
| `references.bib` / figures / tables | — | **No changes** | — |

## What is intentionally NOT in the patch

- **Title** remains `CryptoJEPA: First End-to-End FHE Inference for Action-Conditioned
  JEPA World Models` (your earlier explicit title choice). If you also want the title to
  mirror the narrowed claim, an optional change would be:
  `\title{\CJEPA: First Single-Step End-to-End FHE Latent Prediction for\\ Action-Conditioned
  JEPA World Models}` (plus matching `pdftitle` and running header). This is **not**
  included in `action_control_paper.diff`; decide separately.
- No change to Figures 1–2 (from the prior review pass). Their labels "standardise" and
  "32 candidates" remain; the new text clarifies that Exp3's candidates are one recorded +
  31 perturbed.
- No change to the FHE results, tables, citations, reference numbering, or the
  PENDING/Exp1–4 record. Exp. 4 remains "not run".
- No update to `release/arxiv/`, `release/v0.1.0/RELEASE_NOTES.md`, `CHANGELOG.md`,
  `README.md` or tag `v0.1.0` — those should be updated **after** you accept the patch and
  decide about the tag/version.
- Raw PushT test frames are gitignored; the patch adds only scripts/configs/manifests/
  metrics/summary/logs under `experiments/action_dependence/`.

## Verification of the preview

- Build: `pdflatex` + `bibtex` + `pdflatex` ×2 in the worktree (TeX Live 2025); **39 pp**.
- 0 errors, 0 undefined references/citations, no new warnings; only the two pre-existing
  `0.687 pt` overfull hboxes in Table 1 remain.
- Bibliography untouched; still 49 refs, numbering [1]–[49]; tables 1–18 and figures 1–2
  unchanged (no new float); new cross-ref label `sec:action-control` resolves.
- Preview: `preview_action_control.pdf`; diff: `action_control_paper.diff`.
- Local branch/worktree only; online Overleaf still at `53f670b`; no push.
