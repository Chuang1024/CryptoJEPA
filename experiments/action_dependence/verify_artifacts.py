"""Verify the frozen CryptoJEPA artifacts before the independent action-control test.

Checks (all offline, CPU):
  1. checkpoint <-> configs/tiny.yaml architecture and state-dict compatibility;
  2. checkpoint inference reproduces the stored plaintext references in
     runs/tiny/fhe_eval_samples.npz (ref_pred, z_ctx_last);
  3. checkpoint export reproduces runs/tiny/fhe_weights.npz;
  4. the frozen LeWM target encoder + fixed 2026 random projection + alpha reproduce the
     stored teacher_pred in fhe_eval_samples.npz (validates preprocessing, projection,
     alpha, action normalisation and the LeWM checkpoint);
  5. records SHA-256 hashes of every frozen artifact.

Writes experiments/action_dependence/artifact_verification.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.tiny import build_model  # noqa: E402
from models.export import export_model  # noqa: E402
from models.lewm_repro import IMAGENET_MEAN, IMAGENET_STD, load_lewm  # noqa: E402
import torch.nn.functional as F  # noqa: E402

PROJ_SEED = 2026
ALPHA_RECORDED = 0.9912
HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def latent_metrics(p: np.ndarray, t: np.ndarray) -> dict:
    err = p - t
    return {
        "mse": float(np.mean(err ** 2)),
        "rel_l2": float(np.mean(np.linalg.norm(err, axis=-1) / (np.linalg.norm(t, axis=-1) + 1e-12))),
        "cosine": float(np.mean(np.sum(p * t, -1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(t, axis=-1) + 1e-12))),
        "max_abs": float(np.max(np.abs(err))),
    }


def main() -> None:
    torch.set_num_threads(8)
    torch.manual_seed(0)
    ckpt_path = ROOT / "runs" / "tiny" / "best.pt"
    cfg_path = ROOT / "configs" / "tiny.yaml"
    stats_path = ROOT / "data" / "pusht_stats.json"
    samples_path = ROOT / "runs" / "tiny" / "fhe_eval_samples.npz"
    weights_path = ROOT / "runs" / "tiny" / "fhe_weights.npz"
    lewm_path = ROOT.parent / "external" / "lewm-hf" / "weights.pt"

    cfg = yaml.safe_load(open(cfg_path))
    stats = json.load(open(stats_path))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_cfg = ckpt["cfg"]
    arch_keys = (
        "data.image_size", "data.patch_size", "data.in_channels", "data.history_size",
        "data.frameskip", "data.action_chunk", "model.model_dim", "model.latent_dim",
        "model.mlp_dim", "model.heads", "model.encoder_depth", "model.predictor_depth",
        "model.attention", "model.encoder_attention", "model.activation", "model.norm",
        "model.action_encoder.hidden_dim", "model.action_encoder.activation",
        "model.action_encoder.bias", "model.action_conditioning", "model.projector",
    )

    def get(c, dotted):
        cur = c
        for k in dotted.split("."):
            cur = cur[k]
        return cur

    arch_diffs = {
        k: {"configs_tiny_yaml": get(cfg, k), "ckpt_cfg": get(ckpt_cfg, k)}
        for k in arch_keys if get(cfg, k) != get(ckpt_cfg, k)
    }
    # Build from canonical config. train_distill.py sets model.target_encoder=None before
    # saving, so the checkpoint contains only the deployed student weights; mirror that.
    model = build_model(cfg, seed=int(cfg.get("seed", 3072)))
    model.target_encoder = None
    res = model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    # Export check.
    exp = export_model(model, cfg)
    fw = np.load(weights_path)
    exp_keys, fw_keys = set(exp), set(fw.files)
    export_diffs = {}
    for k in sorted(exp_keys & fw_keys):
        a = exp[k].astype(np.float64)
        b = fw[k].astype(np.float64)
        export_diffs[k] = float(np.max(np.abs(a - b))) if a.shape == b.shape else None
    export_check = {
        "keys_equal": bool(exp_keys == fw_keys),
        "missing_in_fhe": sorted(exp_keys - fw_keys),
        "extra_in_fhe": sorted(fw_keys - exp_keys),
        "max_abs_diff": max([v for v in export_diffs.values() if v is not None], default=0.0),
        "per_key_max_abs_diff": export_diffs,
        "exact_match_1e-12": bool(all(v is not None and v < 1e-12 for v in export_diffs.values())),
    }

    # Student reference check on the 16 stored held-out samples.
    d = np.load(samples_path)
    frames = d["frames"]
    actions = d["actions"]
    with torch.no_grad():
        x = torch.from_numpy(frames.astype(np.float32))
        a = torch.from_numpy(actions.astype(np.float32))
        z = model.encode(x)
        pred = model.predict(z, a)[:, -1].numpy()
        zctx = z[:, -1].numpy()
    ref_pred = d["ref_pred"]
    z_ctx_last = d["z_ctx_last"]
    z_target = d["z_target"]
    teacher_pred = d["teacher_pred"]
    student_check = {
        "ref_pred_max_abs_diff": float(np.max(np.abs(pred - ref_pred))),
        "z_ctx_last_max_abs_diff": float(np.max(np.abs(zctx - z_ctx_last))),
        "pred_mse_vs_z_target": latent_metrics(pred, z_target),
        "context_copy_mse_vs_z_target": latent_metrics(zctx, z_target),
        "stored_teacher_pred_mse_vs_z_target": latent_metrics(teacher_pred, z_target),
        "z_target_rms": float(np.sqrt(np.mean(z_target ** 2))),
    }

    # Teacher/projection/alpha check using the two context frames and two action chunks.
    teacher = load_lewm(str(lewm_path), device="cpu")
    pmean = np.asarray(stats["pixel_mean"], dtype=np.float32).reshape(1, 1, 3, 1, 1)
    pstd = np.asarray(stats["pixel_std"], dtype=np.float32).reshape(1, 1, 3, 1, 1)
    # fhe_eval_samples.frames are pixel-normalised 32x32 frames; invert to [0,1].
    x01 = frames.astype(np.float32) * pstd + pmean
    B, H, C, h, w = x01.shape
    xt = torch.from_numpy(x01).reshape(B * H, C, h, w)
    xt = F.interpolate(xt, size=(224, 224), mode="bilinear", align_corners=False)
    xt = xt.reshape(B, H, C, 224, 224)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1)
    xt = (xt - mean) / std
    at = torch.from_numpy(actions.astype(np.float32))
    with torch.no_grad():
        o = teacher.encode(xt, at)
        p_raw = teacher.predict(o["emb"][:, :2], o["act_emb"][:, :2])[:, -1].numpy()  # (B,192)
    rng = np.random.default_rng(PROJ_SEED)
    proj = rng.normal(0.0, 1.0 / np.sqrt(192.0), size=(64, 192)).astype(np.float32)
    proj_hash = hashlib.sha256(proj.tobytes()).hexdigest()
    raw = p_raw @ proj.T  # (B,64), un-scaled
    # Fit the single global scale s with stored = s * raw (least squares), alpha = 1/s.
    s = float(np.sum(teacher_pred.astype(np.float64) * raw.astype(np.float64)) /
              np.sum(raw.astype(np.float64) ** 2))
    alpha_est = 1.0 / s
    rec = raw / ALPHA_RECORDED
    teacher_check = {
        "projection_seed": PROJ_SEED,
        "projection_shape": list(proj.shape),
        "projection_sha256": proj_hash,
        "alpha_recorded": ALPHA_RECORDED,
        "alpha_estimated_from_stored_teacher_pred": alpha_est,
        "alpha_relative_diff_vs_recorded": float(abs(alpha_est - ALPHA_RECORDED) / ALPHA_RECORDED),
        "teacher_pred_recon_max_abs_diff_using_0.9912": float(np.max(np.abs(rec - teacher_pred))),
        "teacher_pred_recon_mse_using_0.9912": float(np.mean((rec - teacher_pred) ** 2)),
        "teacher_pred_recon_relative_l2_using_0.9912": float(
            np.mean(np.linalg.norm(rec - teacher_pred, axis=-1) /
                    (np.linalg.norm(teacher_pred, axis=-1) + 1e-12))),
        "projection_std_expected": float(1.0 / np.sqrt(192.0)),
        "projection_std_observed": float(proj.std()),
    }

    out = {
        "repo": str(ROOT),
        "repo_branch": "exp-action-dependence",
        "frozen_artifacts": {
            "configs/tiny.yaml": {"sha256": sha256(cfg_path)},
            "runs/tiny/best.pt": {"sha256": sha256(ckpt_path), "bytes": ckpt_path.stat().st_size,
                                   "epoch": int(ckpt["epoch"]), "align_weight": float(ckpt.get("align_weight", -1))},
            "data/pusht_stats.json": {"sha256": sha256(stats_path)},
            "runs/tiny/fhe_eval_samples.npz": {"sha256": sha256(samples_path)},
            "runs/tiny/fhe_weights.npz": {"sha256": sha256(weights_path)},
            "external/lewm-hf/weights.pt": {"sha256": sha256(lewm_path), "bytes": lewm_path.stat().st_size},
        },
        "checkpoint_config_vs_configs_tiny_yaml": {
            "architecture_differences": arch_diffs,
            "note": "best.pt embeds a legacy training-config block (target_encoder=ema, sigreg, lr=1e-3, epochs=30); the deployed architecture fields match configs/tiny.yaml exactly, and train_distill.py does not use those legacy training fields. See runs/tiny/config.yaml note in paper App. A. Model is loaded from configs/tiny.yaml with a strict state-dict load.",
            "legacy_training_fields": {
                "model.target_encoder": {"configs_tiny_yaml": get(cfg, "model.target_encoder"),
                                          "ckpt_cfg": get(ckpt_cfg, "model.target_encoder")},
                "loss.sigreg_weight": {"configs_tiny_yaml": get(cfg, "loss.sigreg_weight"),
                                       "ckpt_cfg": get(ckpt_cfg, "loss.sigreg_weight")},
                "train.lr": {"configs_tiny_yaml": get(cfg, "train.lr"), "ckpt_cfg": get(ckpt_cfg, "train.lr")},
                "train.epochs": {"configs_tiny_yaml": get(cfg, "train.epochs"), "ckpt_cfg": get(ckpt_cfg, "train.epochs")},
                "train.weight_decay": {"configs_tiny_yaml": get(cfg, "train.weight_decay"),
                                        "ckpt_cfg": get(ckpt_cfg, "train.weight_decay")},
                "align_weight": {"configs_tiny_yaml": get(cfg, "loss.align_weight"),
                                 "ckpt_cfg": "absent (legacy loss block)",
                                 "ckpt_top_level": float(ckpt.get("align_weight", -1))},
            },
            "checkpoint_state_dict": "best.pt['model'] has no target_encoder.* keys (train_distill.py sets model.target_encoder=None before checkpointing); loaded strictly after the same setting.",
        },
        "student_reproduction_on_16_fhe_samples": student_check,
        "export_vs_fhe_weights": export_check,
        "teacher_projection_alpha_check": teacher_check,
        "source_provenance": {
            "stats_source": stats.get("source"),
            "stats_seed": stats.get("seed"),
            "stats_episodes": stats.get("episodes"),
            "stats_val_episode_ids": stats.get("val_episode_ids"),
            "alpha_source": "scripts/build_targets.py: alpha = sqrt(mean(train_latents**2)) over the 30k train windows; recorded as 0.9912 in research/model_analysis.md, docs/design.md, .private/FACTS.md, and paper Table 2/§5.3. Exact float not stored in tracked artifacts; 0.9912 is the frozen recorded value.",
            "projection_source": "scripts/build_targets.py: np.random.default_rng(2026).normal(0, 1/sqrt(192), (64,192)); projection SHA recorded above.",
        },
    }
    out_path = HERE / "artifact_verification.json"
    json.dump(out, open(out_path, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
