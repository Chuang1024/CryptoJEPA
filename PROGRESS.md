# PROGRESS — CryptoJEPA

## 2026-12-15

### Infrastructure
- Cloned `CryptoJEPA` (empty) and Overleaf `paper` repo. Pushed initial scaffolding.
- GPU host: NVIDIA H20 (96 GB), 128 vCPU, 1.2 TB RAM, Ubuntu 22.04, CUDA 12.8,
  PyTorch 2.8. Dataset (13.1 GB `pusht_expert_train.h5.zst`) downloaded from
  `hf-mirror.com`; checkpoint `quentinll/lewm-pusht` (72 MB) downloaded.
- OpenFHE 1.6.1: PyPI wheel for Ubuntu 24.04 needs GLIBCXX_3.4.32 (unavailable);
  Ubuntu 22.04 wheel is cp310 only -> conda env `fhe` (Python 3.10),
  `openfhe==1.6.1.0.22.4` works.
- **Novelty audit completed** (independent subagent, `research/`): no direct prior
  work found; 49 verified references; 324 logged queries; closest works are
  Lensemble (federated JEPA training, no FHE), BYOL+FL+DP+simulated HE gradients,
  generic FHE transformer inference, encrypted MPC/RL. Details in
  `research/novelty_audit.md`, `research/related_work.md`.

### FHE engine — working end-to-end
- Chose **FIXEDMANUAL** CKKS (explicit rescale, deterministic levels) after profiling:
  FLEXIBLEAUTO's lazy rescale caused repeated internal rescales (339-392 s/inference);
  FIXEDMANUAL with batched rescales gives ~135 s/inference on an idle host.
- Parameters: N=2^16, 32768 slots, first mod 60 b, scale 40 b, depth 28,
  HEStd_128_classic; 51 rotation indices; eval key 6.05 GB; fresh ct 30.4 MB.
- **Slot layout v2**: duplicated state `[x,x]` in 256-slot token blocks; cyclic BSGS
  linear layers (positive rotations +1..+7, +8..+56; 64 ct-pt, 8 sub-rescales);
  two-sided BSGS patch embedding (192 -> 3x64 chunks); 6-offset block-sum with
  duplicated Q/K; causal mask-free attention (padded frame stride 33, action stride 3);
  1 encoder block + 2 predictor blocks; depth 26 <= 28; no bootstrapping.
- **Validated**: slot-level simulator matches the PyTorch CryptoJEPA-Tiny model to
  ~1e-7 (single) / 5e-6 (packed B=5); real OpenFHE CKKS run of the full pipeline
  matches the simulator to max abs 4.4e-6, rel L2 5.8e-5, cosine 1.000000.
- Measured single-candidate latency: encoder 84.5 s, action encoder 11.3 s,
  predictor 39.2 s -> evaluation ~135 s; client encryption 0.44 s; upload 60.8 MB;
  download 3.1-4.2 MB; keygen ~3 s; eval-key load 12.6 s; graph build ~33-41 s.
  (Host timing varies; one run under concurrent load measured 339 s.)
- 51 rotation indices key set; op counts single: 577 rotations, 1741 ct-pt,
  42 ct-ct, 25 squares, 274 rescales, 6 level burns.

### Model / data
- Official LeWM checkpoint inspected (ViT-tiny 12x192, 6-layer AdaLN predictor,
  action Embedder 10->768->192, projector/pred_proj BatchNorm MLPs; MIT license).
  LeWM uses shared encoder + SIGReg (no EMA target); CryptoJEPA-Tiny adds an EMA
  target encoder (ablatable) to cover the standard JEPA mechanism.
- `models/tiny.py` (CryptoJEPA-Tiny PyTorch reference), `models/export.py` (folded
  FHE weights), `models/train_tiny.py` (EMA/shared target, SIGReg, state probe),
  `scripts/prepare_pusht.py` (PushT data prep), `src/fhe/*` (engine), tests
  (`tests/unit/test_sim_graph.py`), `benchmarks/fhe_smoke.py`.
- PushT dataset decompression + compact dataset preparation running (30k train /
  3k val 32x32 samples; 128 x 224x224 samples for the LeWM plaintext reproduction).

### Next
- Train CryptoJEPA-Tiny (plaintext): variants (EMA vs shared target, 1 vs 2
  encoder blocks, H=2; MLP 64 vs 128) and pick the FHE-feasible best.
- Reproduce official LeWM plaintext prediction on PushT (M1).
- Build client/server process split + serialization demo; benchmark B sweep.
- Export trained weights, run FHE correctness on 10+ real samples.
