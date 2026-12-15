"""Build frozen-LeWM target latents for CryptoJEPA-Tiny (offline, plaintext).

Teacher: the official LeWorldModel checkpoint (ViT-tiny encoder + projector) applied
to the 32x32 Tiny frames upsampled to 224x224 (ImageNet normalisation), followed by
a fixed random projection 192 -> 64 and a fixed scalar normalisation so that target
latents have unit RMS.  Targets are *fixed* (no EMA, no collapse): they provide the
latent prediction objective and the anti-collapse anchor for the FHE-friendly
context encoder / predictor.  The target encoder and projection are only used
offline for training and scoring; they are not part of the FHE inference graph.

Outputs (in --out):
  pusht_targets.npz :
      train_latents (N,3,64)  val_latents (N,3,64)   teacher latents for frames 0,1,2
      val_lewm_pred (N,64)    LeWM predictor output for token t=1 (frame 2) in target space
      train_lewm_pred (N,64)
      proj (64,192)  alpha (scalar)
  pusht_lewm_eval_targets.npz :
      latents (128,4,64)  lewm_pred (128,64)  copy (128,64)  states (128,4,7) ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.lewm_repro import IMAGENET_MEAN, IMAGENET_STD, load_lewm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/root/autodl-tmp/CryptoJEPA/hf/weights.pt")
    ap.add_argument("--tiny", default="/root/autodl-tmp/CryptoJEPA/data/pusht_tiny.npz")
    ap.add_argument("--lewm-eval", default="/root/autodl-tmp/CryptoJEPA/data/pusht_lewm_eval.npz")
    ap.add_argument("--stats", default="/root/autodl-tmp/CryptoJEPA/data/pusht_stats.json")
    ap.add_argument("--out", default="/root/autodl-tmp/CryptoJEPA/data")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--latent-dim", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    device = torch.device(args.device)
    stats = json.load(open(args.stats))
    am = np.asarray(stats["action_mean"], dtype=np.float32)
    asd = np.asarray(stats["action_std"], dtype=np.float32)
    if am.shape[0] == 2:
        am = np.tile(am, 5); asd = np.tile(asd, 5)

    teacher = load_lewm(args.weights, device=device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)

    def to224(frames32):
        """frames32: (B,T,3,32,32) normalised -> (B,T,3,224,224) ImageNet-normalised."""
        b, t = frames32.shape[:2]
        x = torch.from_numpy(frames32).to(device).reshape(b * t, 3, 32, 32)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = x.reshape(b, t, 3, 224, 224)
        return (x - mean) / std

    rng = np.random.default_rng(args.seed)
    proj = rng.normal(0.0, 1.0 / np.sqrt(192.0), size=(args.latent_dim, 192)).astype(np.float32)
    proj_t = torch.from_numpy(proj).to(device)

    tiny = np.load(args.tiny)
    out = {}
    for split in ("train", "val"):
        f = tiny[f"{split}_frames"]                    # (N,3,32,32,3) uint8
        x = f.astype(np.float32) / 255.0
        x = x.transpose(0, 1, 4, 2, 3)                 # (N,3,3,32,32)
        N = len(x)
        lat = np.zeros((N, 3, args.latent_dim), dtype=np.float32)
        preds = np.zeros((N, args.latent_dim), dtype=np.float32)
        t0 = time.time()
        with torch.no_grad():
            for s in range(0, N, args.batch_size):
                xb = to224(x[s:s + args.batch_size])
                ab = torch.from_numpy(((tiny[f"{split}_actions"][s:s + args.batch_size] - am) / asd)).float().to(device)
                o = teacher.encode(xb, ab)             # emb (B,3,192), act_emb (B,3,192)
                e = o["emb"]                           # (B,3,192)
                y = e @ proj_t.T                       # (B,3,64)
                lat[s:s + args.batch_size] = y.cpu().numpy()
                p = teacher.predict(o["emb"][:, :2], o["act_emb"][:, :2])[:, -1]
                preds[s:s + args.batch_size] = (p @ proj_t.T).cpu().numpy()
                if (s // args.batch_size) % 20 == 0:
                    print(f"[targets] {split} {s}/{N} ({time.time()-t0:.0f}s)", flush=True)
        out[f"{split}_latents"] = lat
        out[f"{split}_lewm_pred"] = preds
        print(f"[targets] {split}: latents {lat.shape} enc+pred {time.time()-t0:.0f}s", flush=True)

    # scalar normalisation so that train target latents have unit RMS
    alpha = float(np.sqrt(np.mean(out["train_latents"] ** 2)))
    print(f"[targets] alpha (train RMS) = {alpha:.4f}")
    for k in ("train_latents", "val_latents"):
        out[k] = (out[k] / alpha).astype(np.float32)
    for k in ("train_lewm_pred", "val_lewm_pred"):
        out[k] = (out[k] / alpha).astype(np.float32)
    out["proj"] = proj
    out["alpha"] = np.array([alpha], dtype=np.float32)
    np.savez(os.path.join(args.out, "pusht_targets.npz"), **out)
    print("[targets] wrote pusht_targets.npz")

    # ---------------- official LeWM eval subset (native 224 frames) ----------------
    le = np.load(args.lewm_eval)
    frames = le["frames"]                                   # (N,4,224,224,3)
    N = len(frames)
    x = torch.from_numpy(frames).float().to(device).permute(0, 1, 4, 2, 3) / 255.0
    x = (x - mean) / std
    ab = torch.from_numpy(((le["actions"] - am) / asd)).float().to(device)
    lat = np.zeros((N, 4, args.latent_dim), dtype=np.float32)
    preds = np.zeros((N, args.latent_dim), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, N, 32):
            o = teacher.encode(x[s:s + 32], ab[s:s + 32])
            e = o["emb"]
            lat[s:s + 32] = ((e @ proj_t.T) / alpha).cpu().numpy()
            p = teacher.predict(o["emb"][:, :3], o["act_emb"][:, :3])[:, -1]
            preds[s:s + 32] = ((p @ proj_t.T) / alpha).cpu().numpy()
    np.savez(os.path.join(args.out, "pusht_lewm_eval_targets.npz"),
             latents=lat, lewm_pred=preds, copy=lat[:, 2].copy(),
             states=le["states"].astype(np.float32), actions=le["actions"],
             ep=le["ep"], t=le["t"])
    print("[targets] wrote pusht_lewm_eval_targets.npz")


if __name__ == "__main__":
    main()
