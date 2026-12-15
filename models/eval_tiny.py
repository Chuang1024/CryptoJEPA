"""Plaintext evaluation of CryptoJEPA-Tiny and preparation of FHE test inputs.

Produces:
  results/raw/eval_tiny.json      - full validation metrics (latent + state probe)
  data/fhe_eval_samples.npz       - N held-out samples for Experiment 1/2 (client inputs,
                                    plaintext reference predictions, target latents, states)
  data/fhe_ablation.npz          - one context + 32 candidate actions + plaintext refs
                                    for Experiment 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.tiny import build_model  # noqa: E402


def state_metrics(pred, true):
    err = pred - true
    return {"mse": float(np.mean(err ** 2)), "l2": float(np.mean(np.linalg.norm(err, axis=-1)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/tiny", help="run dir with best.pt and probe.npz")
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "tiny.yaml"))
    ap.add_argument("--data", default="data/pusht_tiny.npz")
    ap.add_argument("--stats", default="data/pusht_stats.json")
    ap.add_argument("--out-json", default="results/raw/eval_tiny.json")
    ap.add_argument("--fhe-dir", default="data")
    ap.add_argument("--n-fhe-samples", type=int, default=16)
    ap.add_argument("--n-candidates", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(0)
    device = torch.device(args.device)

    ckpt = torch.load(os.path.join(args.run, "best.pt"), map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    with open(args.config) as f:
        base_cfg = yaml.safe_load(f)
    # use the checkpoint config (authoritative)
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    probe = dict(np.load(os.path.join(args.run, "probe.npz")))
    stats = json.load(open(args.stats))
    d = np.load(args.data)

    H = cfg["data"]["history_size"]
    am = np.asarray(stats["action_mean"], dtype=np.float32)
    asd = np.asarray(stats["action_std"], dtype=np.float32)
    fs = int(stats.get("frameskip", 5))
    if am.shape[0] * fs == 10:
        am = np.tile(am, fs)
        asd = np.tile(asd, fs)
    sm = probe["state_mean"].reshape(1, -1)
    ss = probe["state_std"].reshape(1, -1)

    def apply_probe(lat):
        X = (lat - probe["mu"]) / probe["sd"]
        X1 = np.concatenate([X, np.ones((len(X), 1), dtype=X.dtype)], axis=1)
        return (X1 @ probe["W"]) * probe["state_std"] + probe["state_mean"]

    # ---------------- full validation evaluation ----------------
    pmean = np.asarray(stats["pixel_mean"], dtype=np.float32).reshape(1, 1, 1, 1, 3)
    pstd = np.asarray(stats["pixel_std"], dtype=np.float32).reshape(1, 1, 1, 1, 3)
    frames = (d["val_frames"].astype(np.float32) / 255.0 - pmean) / pstd   # (N,3,32,32,3)
    frames = frames.transpose(0, 1, 4, 2, 3).astype(np.float32)            # (N,3,3,32,32)
    actions_raw = d["val_actions"]
    actions = (actions_raw - am) / asd
    states = d["val_states"]
    N = len(frames)
    preds, targets, ctx_last = [], [], []
    with torch.no_grad():
        for s in range(0, N, 512):
            x = torch.from_numpy(frames[s:s + 512]).to(device)
            a = torch.from_numpy(actions[s:s + 512]).to(device)
            z = model.encode(x[:, :H])
            zt = model.encode(x[:, 1:], target=True)
            p = model.predict(z, a)
            preds.append(p[:, -1].cpu().numpy())
            targets.append(zt[:, -1].cpu().numpy())
            ctx_last.append(z[:, -1].cpu().numpy())
    preds = np.concatenate(preds); targets = np.concatenate(targets); ctx_last = np.concatenate(ctx_last)

    def lat_metrics(p, t):
        return {"mse": float(np.mean((p - t) ** 2)),
                "rel_l2": float(np.mean(np.linalg.norm(p - t, axis=-1) / (np.linalg.norm(t, axis=-1) + 1e-12))),
                "cosine": float(np.mean(np.sum(p * t, -1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(t, axis=-1) + 1e-12))),
                "max_abs": float(np.max(np.abs(p - t)))}

    true_state = states[:, 2]
    state_pred = apply_probe(preds)
    state_copy = apply_probe(ctx_last)
    state_oracle = apply_probe(targets)
    state_prev = states[:, 1]
    metrics = {
        "run": args.run,
        "epoch": ckpt["epoch"],
        "config": {k: cfg[k] for k in ("data", "model", "loss")},
        "n_val": int(N),
        "latent": {
            "pred_vs_target": lat_metrics(preds, targets),
            "state_keeping_copy": lat_metrics(ctx_last, targets),
            "mean_latent_baseline": lat_metrics(np.broadcast_to(targets.mean(0, keepdims=True), targets.shape).copy(), targets),
        },
        "state_probe": {
            "pred": state_metrics(state_pred, true_state),
            "state_keeping_latent": state_metrics(state_copy, true_state),
            "state_keeping_true_state": state_metrics(state_prev, true_state),
            "target_latent_oracle": state_metrics(state_oracle, true_state),
        },
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics["latent"], indent=2))
    print(json.dumps(metrics["state_probe"], indent=2))

    # ---------------- FHE sample export ----------------
    rng = np.random.default_rng(args.seed)
    n_fhe = min(args.n_fhe_samples, N)
    sel = np.sort(rng.choice(N, size=n_fhe, replace=False))
    # plaintext reference for exact FHE comparison: context encoder + predictor
    with torch.no_grad():
        x = torch.from_numpy(frames[sel]).to(device)
        a = torch.from_numpy(actions[sel]).to(device)
        z = model.encode(x[:, :H])
        ref_pred = model.predict(z, a)[:, -1].cpu().numpy()
        zt = model.encode(x[:, 1:], target=True)[:, -1].cpu().numpy()
        zc = z[:, -1].cpu().numpy()
    out = {
        "frames": frames[sel][:, :H].astype(np.float32),      # (N,H,3,32,32) normalised
        "actions": actions[sel].astype(np.float32),           # (N,H,10) normalised
        "ref_pred": ref_pred.astype(np.float32),
        "z_target": zt.astype(np.float32),
        "z_ctx_last": zc.astype(np.float32),
        "state_prev": states[sel, 1].astype(np.float32),
        "state_next": states[sel, 2].astype(np.float32),
        "val_idx": sel.astype(np.int32),
    }
    os.makedirs(args.fhe_dir, exist_ok=True)
    np.savez(os.path.join(args.fhe_dir, "fhe_eval_samples.npz"), **out)
    print(f"[eval] wrote fhe_eval_samples.npz: N={n_fhe}")

    # ---------------- ablation sample: one context + B candidate actions ----------------
    base = sel[0]
    Hc = frames[base, :H].copy()                       # (H,3,32,32)
    a0 = actions[base, 0].copy()                       # fixed context action
    a1_true = actions[base, 1].copy()
    B = args.n_candidates
    a1_cands = np.zeros((B, 10), dtype=np.float32)
    a1_cands[0] = a1_true
    noise = rng.normal(0, 0.5, size=(B - 1, 10)).astype(np.float32)
    a1_cands[1:] = a1_true[None, :] + noise
    acts = np.stack([np.broadcast_to(a0, (B, 10)), a1_cands], axis=1).astype(np.float32)  # (B,H,10)
    with torch.no_grad():
        xb = torch.from_numpy(np.broadcast_to(Hc[None], (B, H, 3, 32, 32)).copy()).to(device)
        ab = torch.from_numpy(acts).to(device)
        zb = model.encode(xb)
        ref_b = model.predict(zb, ab)[:, -1].cpu().numpy()
    np.savez(os.path.join(args.fhe_dir, "fhe_ablation.npz"),
             frames=Hc.astype(np.float32), actions=acts, ref_pred=ref_b.astype(np.float32),
             base_val_idx=np.array([base], dtype=np.int32))
    print(f"[eval] wrote fhe_ablation.npz: B={B}")


if __name__ == "__main__":
    main()
