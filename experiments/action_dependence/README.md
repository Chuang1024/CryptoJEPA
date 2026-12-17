# Independent next-action control for CryptoJEPA-Tiny (plaintext)

**Question.** Does the frozen CryptoJEPA-Tiny predictor use the *next* action chunk
`a1` to improve one-step next-latent prediction? For each held-out window we keep the
frames (`x0,x1`), history action chunk (`a0`) and target latent (`z(x2)`) fixed, and
replace only `a1`:

- **A**: the recorded next-action chunk of that window;
- **B(p)**: a complete next-action chunk taken from a *different* test episode, using
  one of 10 pre-registered donor derangements/permutation seeds;
- **copy**: context-copy baseline `z(x1)` (the paper's reference, not a substitute for A/B).

Primary metric: `Delta = MSE(B) - MSE(A)` on the paper's latent MSE (mean over 64 dims);
positive means the recorded action gives lower next-latent MSE than a donor action from
another episode. Both A and B are compared with the **same observed future** `z(x2)`; B is
not a counterfactual future. Predictions are also compared directly (MSE, L2, cosine) to
separate "the action changes the output" from "the true action is more accurate".

**This is a plaintext experiment: no retraining, no model modification, no FHE rerun, no
new normalization/selection on the test set.**

**Why a new experiment was necessary.** The existing action evidence does not meet this
question: `runs/tiny/fhe_ablation.npz` / Experiment 3 uses one recorded action plus 31
iid Gaussian perturbations of it on the validation split, and compares each candidate's
FHE output with the *plaintext model prediction for that same candidate* (a packing and
numerical-consistency check). It is not an independent test, not a donor-action control,
and does not measure next-latent accuracy against observed futures. The 16 FHE samples
are also from the validation split. No pre-existing experiment therefore met the
independent-test / donor-action requirement, so a new test set was collected.

## Result (formal independent test; 80 episodes, 1,600 windows, 10 donor seeds)

| Quantity (episode-level mean, 95% paired-bootstrap CI) | Value |
|---|---|
| **Δ = MSE(B) − MSE(A)** | **−0.000432 [−0.006624, +0.003044]** |
| MSE(A), recorded action | 0.386562 [0.349377, 0.426124] |
| MSE(B), donor action (mean over 10 donors) | 0.386130 [0.350741, 0.423054] |
| Context-copy MSE, `z(x1)` vs `z(x2)` | 0.492218 [0.455665, 0.530382] |
| MSE(A) − MSE(copy) | −0.105657 [−0.116315, −0.094600] |
| MSE(pred_A, pred_B) | 0.004899 [0.002908, 0.008512] |
| L2(pred_A, pred_B) / cosine(pred_A, pred_B) | 0.4043 / 0.99626 |
| Teacher positive control: Δ for frozen LeWM predictor | +0.071118 [+0.061849, +0.080629] |

- **Primary result: inconclusive / slightly negative.** The pre-registered mean Δ is
  −0.00043 with a 95% CI spanning zero; we **cannot** claim that the recorded next action
  reliably improves one-step prediction. 61/80 episodes have Δ>0 and the median is
  +0.00212 (sign-test p=2.7e-6, exploratory), but the mean is dominated by one episode
  (seed `10044`, one window at `t0=80`: MSE(A)=8.84 vs mean MSE(B)=4.14, with donor ranges
  0.73–10.91) where the quadratic predictor is extremely action-sensitive. Excluding that
  episode (exploratory, not pre-registered): mean Δ=+0.00241 [0.00163, 0.00329]; 5%
  trimmed mean +0.00212 [0.00139, 0.00283]. The effect remains <1% of MSE(A) and none of
  the 10 donor seeds yields a clear positive mean (range −0.0034 to +0.0062).
- **The action path is active but not reliably accurate.** Donor replacement changes the
  prediction (mean pred MSE difference 0.0049, i.e. 1.27% of MSE(A); median 0.0029;
  cosine 0.9963), so the model output does depend on `a1`; however the changes are not
  aligned with the observed future on average. Occasional windows diverge strongly.
- **The model still beats context copy.** MSE(A) is 0.1057 lower than context copy
  (21.5% relative; 79/80 episodes, 88.6% of windows). This predictive signal is not
  explained by the exact next-action chunk in this control; it may come from the context
  encoder/history actions. This experiment does not identify which.
- **Positive control validates the alignment/control.** Applying the identical donor
  protocol to the frozen official LeWM predictor (same target space, 18M parameters,
  plaintext only) gives Δ=+0.0711 [0.0618, 0.0806], with 80/80 episodes positive. This
  shows that the test set, targets, action chunks, donor construction and time alignment
  can detect a genuine next-action benefit when the model has one. The null/mixed result
  for CryptoJEPA-Tiny is therefore about the small student model, not a broken test.
- **Pilot (not included in formal):** 8 episodes (seeds 9900–9907, 160 windows), same
  protocol: Δ=+0.00051 [−0.00335, +0.00411]; teacher Δ=+0.0858. Consistent with the formal
  near-zero student result.

## Verdict on claims

The results support the following narrow statements:

1. CryptoJEPA-Tiny predicts next latents better than context copy on PushT
   (MSE 0.3866 vs 0.4922 on the independent test; validation MSE 0.4433 vs 0.5474).
2. The architecture is action-conditioned and donor-action replacement changes its
   predictions.
3. **We do not have reliable evidence that the recorded next-action chunk lowers
   one-step latent MSE relative to a donor action chunk from another episode.** The
   primary mean Δ is indistinguishable from zero (slightly negative); median/sign
   statistics are positive but small and outlier-sensitive.
4. Do **not** claim action-conditioned planning, counterfactual prediction, action
   ranking, multi-step rollout, or LeWM-scale FHE. The earlier Exp3 remains a packing and
   plaintext/ciphertext numerical-consistency test (1 recorded action + 31 perturbed
   actions), not 32 real futures.

## Independent test set and provenance

- **Code version:** work is on local branch `exp-action-dependence` based on
  `CryptoJEPA` main `4f5c083` (see `git log` for the experiment commits starting at
  `c5b7e37`); **nothing in this branch was pushed**. The proposed paper patch is on a
  separate local paper branch `exp-action-evidence` worktree (HEAD `2239c97`); the online
  Overleaf draft remains `53f670b` (36 pp). Collection logs record the base commit
  `4f5c083`.
- **New PushT episodes** generated with the official `stable-worldmodel` environment and
  policy: `swm/PushT-v1`, `max_episode_steps=200`, `frameskip=5`, 224×224 rendering,
  `WeakPolicy(dist_constraint=100)`, 16 parallel envs, **base seed 10000 → reset seeds
  10000–10079**, policy RNG seed 424242. 80/80 episodes reached the 200-step truncation
  (all length 201); no NaNs; no exclusions; no outcome-based selection.
- **Original data range checked:** the original 600-episode run used base seed 3072 and
  16 envs (`scripts/collect_pusht.py`), i.e. reset seeds 3072–3671 under the same World
  allocator. New seeds 10000–10079 are disjoint; pilot seeds 9900–9907 are also disjoint
  from both. (The original run did not store reset seeds; the range is derived from the
  allocator code. The original run also left `WeakPolicy` unseeded; the new run seeds it
  explicitly for reproducibility.)
- **Stable-worldmodel commit:** new collection used the local upstream clone at
  `21446f1ede6d5284e981bd7b47f432b994e6d812` (HEAD of
  `galilai-group/stable-worldmodel`, committed 2026-10-02). **Provenance discrepancy:** the
  paper / `scripts/collect_pusht.py` refer to commit prefix `7b4c…` (clone of 2026-12-15);
  that prefix does not appear among the 30 most recent upstream commits returned by the
  GitHub API on 2026-12-16 (upstream HEAD is `21446f1`, 2026-10-02), and the local clone
  is a shallow clone at `21446f1`. The new test's exact simulator commit is recorded in
  `collection_log.json`; this should be corrected in the paper's reproducibility text.
- **Frozen model/target artifacts (never refit on test):** checkpoint
  `runs/tiny/best.pt` SHA-256 `f7274bad…021b36` (epoch 60); `configs/tiny.yaml`;
  `data/pusht_stats.json` (original train-split action/pixel scaler); official LeWM
  `external/lewm-hf/weights.pt` SHA-256 `48938400…b15b607`; projection
  `default_rng(2026).normal(0, 1/sqrt(192), (64,192))` (SHA-256 `149639ff…54ef52`);
  alpha **0.9912** (recorded training value, frozen; exact float was not stored in
  tracked artifacts; Δ is invariant to any positive global target scale). All hashes are
  in `artifact_verification.json` and `formal/summary.json`.
- **Artifact verification (see `artifact_verification.json`):**
  - checkpoint on the 16 stored FHE samples reproduces `ref_pred` to 2.4e-6 and
    `z_ctx_last` to 1.5e-6 (max abs);
  - `export_model` matches `fhe_weights.npz` exactly (max abs diff 0.0);
  - LeWM + projection + α reproduce stored `teacher_pred` with rel. L2 6.5e-4; fitted
    α=0.991187 vs recorded 0.9912 (relative diff 1.3e-5);
  - checkpoint embeds a legacy training-config block (EMA/SIGReg/lr=1e-3/epochs=30; the
    paper's Appendix A documents this); deployed architecture fields match
    `configs/tiny.yaml` exactly; the model loads strictly after removing the unused
    `target_encoder` copy (train_distill.py sets it to `None`); all metrics use the
    canonical config + checkpoint weights.
- **New-test diagnostics:** target-latent RMS mean 1.0038 (per-episode mean 1.0026;
  window range 0.665–1.249), consistent with unit-RMS targets without refitting;
  raw action std 0.4994/0.5007 and pixel mean/std closely match the frozen training
  statistics (not used for selection).

## Protocol details

- Windows are **non-overlapping**: `t0 = 0, 10, 20, …, 190`; `x0=f[t0]`, `x1=f[t0+5]`,
  `x2=f[t0+10]`; `a0=actions[t0:t0+5]`, `a1=actions[t0+5:t0+10]`; 20 windows/episode,
  1600 total. This matches the original `build_tiny` construction (`idxs=[t0,t0+5,t0+10]`,
  action chunks `[t0:t0+5]`, `[t0+5:t0+10]`) while using non-overlapping stride 10.
- Target: `z_target = proj(LeWM_encoder(upsample_224(normalize_ImageNet(x2/255)))) / alpha`,
  exactly the target construction in `scripts/build_targets.py`, applied to the new 32×32
  frames.
- Student: `frames` normalized with frozen `pixel_mean/std`; actions normalized with
  frozen `action_mean/std`; `z = model.encode([x0,x1])`; `pred_A = model.predict(z,
  [a0,a1])[:,1]`; `copy = z[:,1]`; `pred_B(p) = model.predict(z, [a0,a1_donor(p)])[:,1]`.
- Donor selection per permutation seed `s`: a random derangement of the 80 included
  episodes; every window of focal episode `e` gets a chunk from donor episode `d(s,e)≠e`,
  drawn uniformly from donor `d`'s 20 next-action chunks at window starts, with RNG seeded
  by `[s, focal_reset_seed, t0]`. Only `a1` changes; `a0`, `x0`, `x1`, `x2` are fixed.
  16,000 donor chunks; 0 same-episode violations; 0 numerically identical chunks.
- Permutation seeds: 20261201–20261210. Bootstrap: 20,000 resamples over episodes, seed
  20261217, percentile 95% CI; episode = resampling unit; episode values average over its
  windows and all 10 permutations; same resampled episodes used for A, B, Δ, copy and
  prediction-difference metrics.
- **Exclusions:** none. All 80 episodes have 20 valid windows; no window was dropped.

## Files

- `collect_test_set.py` — independent PushT collection (official env/policy; records
  reset seeds, raw hashes, diagnostic stats).
- `verify_artifacts.py` / `artifact_verification.json` / `verify_artifacts.log` — frozen
  model/export/teacher/projection verification.
- `run_action_control.py` — targets, A/B/copy, donor derangements, per-window/per-episode
  metrics, paired bootstrap.
- `robustness.py` — exploratory robustness summaries (median/trimmed/winsorized,
  sign test, outlier sensitivity, prediction-difference summaries).
- `make_summary_tables.py` — writes `summary_table.md` and `episodes.csv` for each run.
- `run_all.py` — one-command reproduction.
- `configs/pilot.json`, `configs/formal.json` — pre-registered configs (hashes, seeds,
  window/permutation/bootstrap settings).
- `pilot/` — pilot outputs (8 episodes; not part of formal test): `summary.json`,
  `summary_table.md`, `robustness.json`, `episodes.csv`, `per_episode_metrics.csv`,
  `per_window_metrics.csv`, `per_window_per_perm_metrics.csv`, `episode_manifest.json`,
  `collection_log.json`, `config.json`, logs.
- `formal/` — formal outputs (80 episodes): same set of files + `run.log`/`run_all.log`.
- Raw test data (not committed; gitignored):
  `data/action_dependence/{pilot,formal}_raw/raw_test.npz` (+ manifest/collection log).
  Regenerate with `collect_test_set.py` (or `run_all.py`).
- `中文结论.md` — short Chinese conclusion for the author.
- `paper_patch/` — `action_control_paper.diff` (10-file unified diff), `INSERTION_MAP.md`
  (hunk-by-hunk Overleaf placement) and `preview_action_control.pdf` (39 pp). Prepared on
  a local paper branch/worktree only; the online Overleaf draft and GitHub `main` were
  **not** modified or pushed.

## Reproduction

Environment (CPU-only; no GPU needed): Python 3.13.5, PyTorch 2.8.0+cpu,
torchvision 0.23.0+cpu, numpy 2.3.3, gymnasium 1.4.0, pygame 2.6.1, pymunk 7.4.0,
shapely 2.2.0, opencv-python-headless 5.1.0.95, einops 0.8.2, PyYAML 6.0.5;
`stable-worldmodel` at commit `21446f1` (`D:\DSH\JEPA\stable-worldmodel`).
The experiment ran on CPU (Windows); no FHE/OpenFHE, no GPU, no retraining.

One command (from `CryptoJEPA/`; raw data regenerate automatically if absent):

```bash
python experiments/action_dependence/run_all.py --config experiments/action_dependence/configs/formal.json
```

This runs `verify_artifacts.py` → (collects 80 episodes if missing) →
`run_action_control.py --teacher-baseline` → `robustness.py`, writing outputs to
`experiments/action_dependence/formal/` and raw data to
`data/action_dependence/formal_raw/` (gitignored). The pilot is reproduced with
`--config experiments/action_dependence/configs/pilot.json`. Logs are in
`formal/run_all.log` / `formal/run.log`; expected wall time ≈ 4 min (CPU).

## Limitations

- Single frozen checkpoint, single test set (80 episodes, 1,600 windows); no multi-seed
  retraining (out of scope by request). Episode-level bootstrap captures test-episode
  sampling variability only, not training-seed variability.
- The target space is a fixed random 64-d projection of LeWM, not native LeWM space.
- The donor design tests one specific alternative: a complete next-action chunk from a
  different test episode; it is not a counterfactual rollout and does not test action
  ranking, planning, or multi-step prediction.
- The quadratic predictor is occasionally unstable (one extreme window; heavy tails);
  the primary mean is sensitive to it. We report the pre-registered mean and clearly
  labelled exploratory robust statistics rather than choosing a favourable summary.
- The original collection's exact reset seeds and the `7b4c…` stable-worldmodel commit
  could not be recovered; see provenance notes above.
