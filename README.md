# CryptoJEPA

**First End-to-End FHE Inference for Action-Conditioned JEPA World Models** *(to the best of our knowledge)*

CryptoJEPA enables privacy-preserving JEPA inference directly over encrypted visual
observations and actions. Unlike conventional private-inference systems designed for
classification or autoregressive language generation, CryptoJEPA supports encrypted
latent-state prediction without exposing private inputs or intermediate representations to
the computation server.

CryptoJEPA is, to the best of our knowledge after a systematic novelty audit (49 verified
references; see [`research/novelty_audit.md`](research/novelty_audit.md)), the **first
end-to-end FHE inference system for a JEPA**: a client encrypts visual context frames and
action chunks, a server evaluates the context encoder, action encoder and latent predictor
**entirely on CKKS ciphertexts** (holding no secret key and never decrypting), and the client
decrypts the predicted latent. We aim to be first, not necessarily fastest.

> Novelty scope: "first end-to-end FHE JEPA inference" = encrypted visual encoding +
> encrypted action-conditioned latent prediction under a real two-party CKKS protocol.
> The target encoder of CryptoJEPA-Tiny is the frozen official LeWorldModel encoder and is
> used **offline only** (training targets / evaluation); it is **not** part of the FHE graph.
> No encrypted planning or multi-step rollout is claimed.

---

## What is in v0.1

| deliverable | where |
|---|---|
| Novelty audit, related work, 49 verified references | `research/novelty_audit.md`, `related_work.md`, `references.bib`, `search_log.md` |
| Independent reference audit, figure review, formatting change list (2026-12-16) | `research/reference_audit.md`, `figure_review.md`, `formatting_changes.md` |
| Model analysis, operator profiles, FHE feasibility | `research/model_analysis.md`, `operator_profile*.csv`, `fhe_feasibility.md` |
| Official **LeWorldModel** plaintext reproduction (18.03M params) + operator profile | `models/lewm_repro.py`, `results/raw/lewm_repro.json` |
| **CryptoJEPA-Tiny** — FHE-friendly JEPA (82,368 student params, 60 epochs) | `models/tiny.py`, `models/train_distill.py`, `scripts/build_targets.py`, `runs/tiny/` |
| CKKS slot-level FHE engine with BSGS linear layers, block-sum quadratic attention, polynomial RMSNorm, 51 rotation keys | `src/fhe/` |
| Shared latent-state reuse + multi-action ciphertext packing (Naive / Reuse / Packed) | `src/fhe/model_fhe.py`, `src/client/client.py`, `src/server/server.py`, `benchmarks/run_suite.py` |
| Real client/server split (separate OS processes, serialized ciphertexts over TCP) | `src/client/client.py`, `src/server/server.py`, `src/fhe/protocol.py` |
| Experiments 1–3 (correctness, system performance, B-ablation) | `benchmarks/`, `results/raw/`, `results/tables/` |
| Paper (English LaTeX, 36 pp; Overleaf) | `../paper/` (separate repo), arXiv package in `release/` |
| Reproducibility | `configs/`, `scripts/`, `research/`, `results/`, `Makefile`-style command list below |

## Headline results (measured, raw logs under `results/raw/`)

**Plaintext JEPA (M1).** Official LeWorldModel (18,034,478 params; ViT-tiny 12×192 + 6-layer
AdaLN predictor; official checkpoint) evaluated on 128 PushT samples (224×224):

| metric | LeWM predictor | copy current frame | mean baseline |
|---|---|---|---|
| latent MSE vs next-frame target | **0.0944** | 0.1657 | 0.7625 |
| cosine | **0.9482** | 0.9103 | 0.4510 |

State probe (5-fold CV ridge, standardised state L2): LeWM predicted 1.754 vs copy 1.776 vs
true-state keeping 1.988.

**CryptoJEPA-Tiny (FHE-friendly student).** 82,368 student params; frozen LeWM target encoder
(offline, 32→224 upsampled frames, 192→64 fixed random projection, unit-RMS targets); trained
with latent prediction + alignment losses; best epoch 60. Validation (3,000 windows):

| metric | CryptoJEPA-Tiny | context-copy | teacher-copy | teacher predictor | mean |
|---|---|---|---|---|---|
| latent MSE | **0.4433** | 0.5474 | 0.1904 | 0.1135 | 0.8618 |
| cosine | **0.6969** | 0.6336 | 0.896 | 0.937 | 0.351 |

Tiny improves over the context-copy baseline by **19.0% MSE** and over the mean baseline by
48.6% MSE; the LeWM teacher–student gap (0.443 vs 0.114 MSE) is discussed in
`research/model_analysis.md`.

**End-to-end encrypted inference (real CKKS, client/server split).** Trained weights, single
candidate, OMP_NUM_THREADS=16, 16-vCPU cgroup quota:
encoder 125.1 s + action 20.6 s + predictor 40.6 s = **185.3 s** eval (wall 217.5 s including
setup); FHE vs slot-simulator max abs **1.13e-5**, rel L2 **1.39e-5**, cosine **1.000000**;
levels 14 / 3 / 28 (depth 28); eval keys 6.0528 GB, fresh ciphertext 30.4 MB, upload 60.8 MB,
download 1.05 MB.
* **Experiment 1 (12 held-out samples, client/server split):** FHE vs plaintext cosine
  **1.000000** on all 12, relative L2 **2.75e-5–9.15e-5** (mean 4.62e-5), max abs up to
  **1.95e-4**, evaluation mean **182.8 s** per sample (two concurrent OMP=8 servers).
* **Experiment 3 (Naive/Reuse/Packed, B∈{1,2,4,8,16,32}, one context + B candidate
  actions):** Packed is measured directly at every B and is flat at **182.0–190.3 s**
  evaluation; at B=32 it uses **507 rotations vs 16,064 (Naive) / 6,144 (Reuse)** and cuts
  end-to-end latency by **31.9× vs Naive** and **11.0× vs Reuse** (derived Naive/Reuse at
  B=32; direct Naive B=2 and Reuse B=2,4 confirm the component model), while returning
  1 ciphertext instead of 32 and uploading 60.8 MB instead of ~1.00 GB. All packed
  candidates match plaintext with cosine ≥0.999999999 and relative L2 ≤3.87e-5.
  (Exp3 raw: `results/raw/exp3`; tables: `results/tables/exp3_*`; Exp4 multi-step rollout
  was not run and is not claimed.)

## How CryptoJEPA works

```
CLIENT (holds sk)                                      SERVER (public material only, never sk)
─────────────────                                      ─────────────────────────────────────
resize 224→32, standardise, patchify                   encrypted context frames
encrypt context frames  ── 1 ct (30.4 MB) ──────────▶  patch embed (two-sided BSGS, 192→64)
encrypt action chunk    ── 1 ct (30.4 MB) ──────────▶  encoder block: causal quadratic attention
                                                          a_ij=(q_i·k_j/8)^2 + square MLP (7 lv)
                                                        gather CLS → projector → poly RMSNorm
                                                          z = [z_0, z_1] (latent, RMS≈1)
                                                        action encoder 10→32→64 (3 lv)
                                                        replicate z to B candidates, additive
                                                          conditioning, predictor block (7 lv),
                                                          poly RMSNorm, out_proj → pred (28 lv)
decrypt output ct  ◀── 1 ct (1.05 MB) ───────────────  return predicted latent ciphertext

Naive  : B × (encoder + action + predictor)        client uploads 1 x + B action cts
Reuse  : 1 × encoder + B × (action + predictor)    client uploads 1 x + B action cts
Packed : 1 × encoder + 1 × action + 1 × predictor  client uploads 1 x + 1 packed action ct (B≤32)
```

* **FHE-friendly JEPA block**: causal **quadratic attention** (`a_ij = s_ij²`, no softmax,
  no exponentials/divisions), **square** activation, additive action conditioning, and a
  **polynomial RMSNorm** (`q(r)=0.618797577−0.028625668r+0.000450330r²`, `r=mean(x²)`,
  `z=x·q(r)`) that is the *same function* in PyTorch and in CKKS (no approximation gap).
* **Slot layout**: 32,768 slots = 128 blocks × 256; duplicated token state `[x,x]`;
  patch embed on 3×64 chunks; cyclic BSGS linear layers (8 sub-rescales); block-sum
  attention (6 rotations); CLS gather; replication to `(3b,3b+1)`; packed predictor.
* **CKKS**: N=65536, first modulus 60 b, scaling 40 b, depth 28, `HEStd_128_classic`,
  `FIXEDMANUAL`, 51 rotation indices, no bootstrapping.
* **Security**: two-party semi-honest; server has only context/pk/eval keys and ciphertexts;
  no TEE/MPC/OT/per-layer decryption/plaintext encoder. Leakage: ciphertext sizes, timing,
  number of candidates. See paper §Threat Model and §Security Analysis.

## Repository layout

```
configs/            tiny.yaml, fhe.yaml, lewm.yaml, server.example.env
models/             tiny.py, train_distill.py, train_tiny.py, eval_tiny.py,
                    lewm_repro.py, export.py
scripts/            collect_pusht.py, build_targets.py, operator_profile.py
src/fhe/            layout.py, backends.py, ops.py, model_fhe.py, context.py,
                    inputs.py, protocol.py
src/client/         client.py (keygen, run: encrypt/send/decrypt/score)
src/server/         server.py (ciphertext-only evaluation)
benchmarks/         fhe_smoke.py, run_suite.py (correctness / perf / ablation orchestration), exp3_jobs.json
tests/unit/         test_sim_graph.py (slot simulator == PyTorch)
research/           novelty_audit.md, related_work.md, references.bib, search_log.*,
                    model_analysis.md, fhe_feasibility.md, operator_profile*.csv, params_tiny.csv,
                    reference_audit.md, figure_review.md (+ two page renders), formatting_changes.md
results/            raw/ (JSON logs), tables/ (generated CSV/MD)
docs/design.md      implemented system design + measured numbers
runs/tiny/          final model artifacts (best.pt 342 KB, fhe_weights.npz, metrics, probe,
                    fhe_eval_samples.npz, fhe_ablation.npz)
```

## Quick start / installation

**Requirements.** Linux x86-64 with ~64 GB RAM and ~20 GB free disk for keys/ciphertexts
(16 vCPU or more recommended); Python 3.10 for OpenFHE bindings; Python 3.12 + PyTorch 2.8
for the plaintext models (a GPU is only needed for training / LeWM evaluation). The FHE
runtime is CPU-only.

```bash
# 1) plaintext environment (models, data scripts, LeWM reproduction)
conda create -n cjepa python=3.12 -y && conda activate cjepa
pip install -r requirements.txt          # torch, numpy, PyYAML, einops, stable-worldmodel extras
# 2) FHE environment (OpenFHE 1.6.1 Python bindings, Python 3.10)
conda create -n fhe python=3.10 -y && conda activate fhe
pip install openfhe==1.6.1.0.22.4 numpy
# 3) verify the slot-level graph against PyTorch (no OpenFHE needed)
python tests/unit/test_sim_graph.py       # prints OK
```

A full end-to-end encrypted run needs the key material and experiment inputs (see
§Reproducing): `client.py keygen` → `run_suite.py` (or `benchmarks/fhe_smoke.py` for a
single sample). `configs/server.example.env` lists the server paths; no credentials or
secret keys are included in the repository.

## Roadmap

- **v0.1.0 (this release):** first end-to-end FHE JEPA inference; CryptoJEPA-Tiny; CKKS
  engine (depth 28); Naive/Reuse/Packed; Exp1–3; paper & artifacts.
- **v0.2:** weight normalisation / bounded activations for stable long training and deeper
  students; 2-block encoder within the depth budget; stronger latent-prediction quality.
- **v0.3:** encrypted multi-step rollout / planning (bootstrapping or client-mediated
  composition), multi-context batching and $B>32$ packing; timing/size leakage mitigation.
- **v0.4:** GPU CKKS (e.g. FIDESlib-style backends), LeWM-scale encrypted inference,
  malicious-server security / verifiable inference, larger PushT/V-JEPA-style evaluations.

## Reproducing (compute host)

Environment: Ubuntu 22.04, NVIDIA H20, PyTorch 2.8 (base conda Python 3.12); OpenFHE 1.6.1
Python bindings in a separate Python 3.10 conda env (`openfhe==1.6.1.0.22.4`). The 16-vCPU
cgroup quota makes `OMP_NUM_THREADS=8/16` important (default threading oversubscribes).

```bash
# 1) data: regenerate PushT with the official stable-worldmodel env + WeakPolicy (600 eps)
python scripts/collect_pusht.py --out data --episodes 600 --seed 3072
# 2) offline LeWM target latents (frozen teacher; not in the FHE graph)
python scripts/build_targets.py --weights hf/weights.pt --tiny data/pusht_tiny.npz \
    --lewm-eval data/pusht_lewm_eval.npz --stats data/pusht_stats.json --out data
# 3) train CryptoJEPA-Tiny (stopped at best epoch 60 of 240)
python models/train_distill.py --config configs/tiny.yaml --data data/pusht_tiny.npz \
    --targets data/pusht_targets.npz --stats data/pusht_stats.json --out runs/tiny \
    --epochs 240 --batch-size 256 --lr 1e-4 --weight-decay 0.02
# 4) FHE keys (client material + server bundle without sk)
python src/client/client.py keygen --keydir fhe_keys/tiny --server-keys fhe_keys/tiny_server \
    --out results/raw/keygen.json
# 5) real client/server experiments (separate OS processes, TCP, serialized cts)
python benchmarks/run_suite.py --suite correctness --samples 12 --nshards 2 --omp-threads 8 \
    --keydir fhe_keys/tiny --server-keys fhe_keys/tiny_server \
    --weights runs/tiny/fhe_weights.npz \
    --data-eval runs/tiny/fhe_eval_samples.npz --data-ablation runs/tiny/fhe_ablation.npz \
    --outdir results/raw/exp1
python benchmarks/run_suite.py --suite ablation --nshards 2 --omp-threads 8 \
    --jobs-json exp3_jobs.json --keydir fhe_keys/tiny --server-keys fhe_keys/tiny_server \
    --weights runs/tiny/fhe_weights.npz --data-eval runs/tiny/fhe_eval_samples.npz \
    --data-ablation runs/tiny/fhe_ablation.npz --outdir results/raw/exp3
# 6) slot-simulator vs PyTorch unit check (no OpenFHE needed)
python tests/unit/test_sim_graph.py
# 7) LeWM reproduction + operator profile
python models/lewm_repro.py --weights hf/weights.pt --data data/pusht_lewm_eval.npz \
    --stats data/pusht_stats.json --out results/raw/lewm_repro.json \
    --profile research/operator_profile_lewm.csv
```

Note on data: the official preprocessed PushT `.h5` (13.1 GB) expands to >40 GB and did not fit
the 50 GB ephemeral disk; we regenerated PushT with the **official** `stable-worldmodel`
environment and collection policy (`swm/PushT-v1`, `WeakPolicy(dist_constraint=100)`, seed
3072, 600 episodes, frameskip 5) and validated the data with the pretrained LeWM checkpoint
(low prediction error, cosine 0.948 on native 224×224 frames). Details and provenance:
`research/model_analysis.md` §Data.

## Limitations (v0.1)

* CryptoJEPA-Tiny is 82k params vs LeWM's 18M; it predicts LeWM latents with MSE 0.443 vs
  0.114, cosine 0.697 vs 0.937. This is a first feasibility system, not a LeWM-scale FHE model.
* Quadratic activations are unstable for long training without normalisation; training stops
  at epoch 60 (240-epoch budget). Weight normalisation / bounded activations are future work.
* Depth 28 without bootstrapping is a hard ceiling; `B ≤ 32` candidates share one context
  ciphertext; one context per packed inference; no encrypted multi-step rollout/planning.
* Server-side runtime is CPU-only (185 s single candidate, 16-vCPU quota); not competitive with
  plaintext (LeWM 5–10 ms/sample) — "first, not fastest".
* Semi-honest two-party security only; timing/size leakage is not mitigated; malicious security
  and formal leakage analysis are future work.

## Citation

```bibtex
@misc{cryptojepa2026,
  title  = {CryptoJEPA: First End-to-End FHE Inference for Action-Conditioned JEPA World Models},
  author = {Tingchuang Zhang},
  year   = {2026},
  note   = {Preprint; code and artifacts: https://github.com/Chuang1024/CryptoJEPA}
}
```

## License

MIT — see [`LICENSE`](LICENSE). LeWorldModel checkpoint/upstream code retains its own license;
see `research/related_work.md` and the upstream repository for attribution.
