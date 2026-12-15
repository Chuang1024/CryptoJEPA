"""Train CryptoJEPA-Tiny on PushT.

Objective (LeWM-style latent prediction + anti-collapse):

    z        = Encoder(x_context)                     # (B, H, D)
    z_target = stopgrad(TargetEncoder(x_next))        # (B, H, D)  (EMA target; or shared encoder)
    pred     = Predictor(z, ActionEncoder(a))         # (B, H, D)
    loss     = MSE(pred, z_target) + lambda * SIGReg(z)

Run (compute host):
    python models/train_tiny.py --config configs/tiny.yaml --data data/pusht_tiny.npz \
        --stats data/pusht_stats.json --out runs/tiny_ema --epochs 40
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.tiny import SIGReg, build_model, init_weights  # noqa: E402
from models.export import export_model, save_export  # noqa: E402


def load_data(data_path, stats_path):
    with open(stats_path) as f:
        stats = json.load(f)
    z = np.load(data_path)
    act_mean = np.asarray(stats["action_mean"], dtype=np.float32)
    act_std = np.asarray(stats["action_std"], dtype=np.float32)
    frameskip = int(stats.get("frameskip", 5))
    if act_mean.shape[0] * frameskip == 10:
        act_mean = np.tile(act_mean, frameskip)
        act_std = np.tile(act_std, frameskip)
    pix_mean = np.asarray(stats["pixel_mean"], dtype=np.float32).reshape(1, 1, 1, 1, 3)
    pix_std = np.asarray(stats["pixel_std"], dtype=np.float32).reshape(1, 1, 1, 1, 3)
    out = {}
    for split in ("train", "val"):
        frames = z[f"{split}_frames"]  # (N,3,32,32,3) uint8
        actions = z[f"{split}_actions"]  # (N,2,10)
        states = z[f"{split}_states"]  # (N,3,7)
        # per-channel standardisation (zero mean, unit variance) from train stats
        x = (frames.astype(np.float32) / 255.0 - pix_mean) / pix_std
        a = (actions - act_mean) / act_std
        out[split] = {
            "frames": x.transpose(0, 1, 4, 2, 3).copy(),  # (N,3,3,32,32)
            "actions": a.astype(np.float32),
            "states": states.astype(np.float32),
        }
    return out, stats


def evaluate(model, sigreg, data, cfg, device, batch_size=512, target_mode="ema"):
    model.eval()
    H = cfg["data"]["history_size"]
    lam = cfg["loss"]["sigreg_weight"]
    ls = float(cfg["loss"].get("latent_scale", 1.0))
    preds, targets, ctx_last, states_next = [], [], [], []
    tot_mse, tot_cos, tot_n = 0.0, 0.0, 0
    zstd_sum, zstd_n, zmax_sum = 0.0, 0, 0.0
    with torch.no_grad():
        N = len(data["frames"])
        for s in range(0, N, batch_size):
            x = torch.from_numpy(data["frames"][s: s + batch_size]).to(device)
            a = torch.from_numpy(data["actions"][s: s + batch_size]).to(device)
            z = model.encode(x[:, :H])
            if target_mode == "ema":
                zt = model.encode(x[:, 1:], target=True)
            else:
                zt = model.encode(x[:, 1:])
            p_scaled = model.predict(z * ls, a)
            p = p_scaled / ls
            mse = (p_scaled - zt * ls).pow(2).mean()
            cos = F.cosine_similarity(p_scaled.reshape(-1, p.size(-1)), (zt * ls).reshape(-1, zt.size(-1)), dim=-1).mean()
            preds.append(p[:, -1].cpu().numpy())
            targets.append(zt[:, -1].cpu().numpy())
            ctx_last.append(z[:, -1].cpu().numpy())
            states_next.append(data["states"][s: s + batch_size, 2])
            zstd_sum += float(z.std(dim=(0, 1)).mean().item()) * len(x)
            zmax_sum += float(z.abs().max().item()) * len(x)
            zstd_n += len(x)
            tot_mse += mse.item() * len(x)
            tot_cos += cos.item() * len(x)
            tot_n += len(x)
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    ctx_last = np.concatenate(ctx_last)
    states_next = np.concatenate(states_next)
    return {
        "pred_mse": tot_mse / tot_n,
        "pred_cos": tot_cos / tot_n,
        "z_std": zstd_sum / max(1, zstd_n),
        "z_max": zmax_sum / max(1, zstd_n),
        "pred_last_mse": float(np.mean((preds - targets) ** 2)),
        "pred_last_cos": float(np.mean(
            np.sum(preds * targets, -1) / (np.linalg.norm(preds, axis=-1) * np.linalg.norm(targets, axis=-1) + 1e-12))),
        "copy_last_mse": float(np.mean((ctx_last - targets) ** 2)),
        "mean_last_mse": float(np.mean((targets.mean(0, keepdims=True) - targets) ** 2)),
        "preds": preds, "targets": targets, "ctx_last": ctx_last, "states_next": states_next,
    }


def fit_probe(train_latents, train_states):
    """Ridge regression latent -> standardised state. Returns (W, b, state_mean, state_std)."""
    mu = train_latents.mean(0, keepdims=True)
    sd = train_latents.std(0, keepdims=True) + 1e-6
    X = (train_latents - mu) / sd
    sm = train_states.mean(0, keepdims=True)
    ss = train_states.std(0, keepdims=True) + 1e-6
    Y = (train_states - sm) / ss
    X1 = np.concatenate([X, np.ones((len(X), 1), dtype=X.dtype)], axis=1)
    # ridge: (X^T X + lam I) w = X^T Y
    A = X1.T @ X1 + 1e-3 * np.eye(X1.shape[1], dtype=X1.dtype)
    W = np.linalg.solve(A, X1.T @ Y)
    return {"mu": mu, "sd": sd, "W": W, "state_mean": sm, "state_std": ss}


def apply_probe(probe, latents):
    X = (latents - probe["mu"]) / probe["sd"]
    X1 = np.concatenate([X, np.ones((len(X), 1), dtype=X.dtype)], axis=1)
    Y = X1 @ probe["W"]
    return Y * probe["state_std"] + probe["state_mean"]


def state_metrics(pred_state, true_state):
    err = pred_state - true_state
    mse = float(np.mean(err ** 2))
    l2 = float(np.mean(np.linalg.norm(err, axis=-1)))
    return {"mse": mse, "l2": l2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "tiny.yaml"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "pusht_tiny.npz"))
    ap.add_argument("--stats", default=os.path.join(ROOT, "data", "pusht_stats.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "tiny"))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--target", choices=["ema", "shared"], default=None)
    ap.add_argument("--encoder-depth", type=int, default=None)
    ap.add_argument("--predictor-depth", type=int, default=None)
    ap.add_argument("--mlp-dim", type=int, default=None)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tail-weight", type=float, default=None,
                    help="weight of mean(z^4) range regulariser (0 disables)")
    ap.add_argument("--sigreg-weight", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--latent-scale", type=float, default=None,
                    help="predictor operates on latent_scale * z (targets scaled likewise)")
    ap.add_argument("--var-weight", type=float, default=None)
    ap.add_argument("--shape-sigreg", type=int, default=None,
                    help="1: scale-invariant SIGReg (shape only); 0: raw SIGReg")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.target is not None:
        cfg["model"]["target_encoder"] = args.target
    if args.encoder_depth is not None:
        cfg["model"]["encoder_depth"] = args.encoder_depth
    if args.predictor_depth is not None:
        cfg["model"]["predictor_depth"] = args.predictor_depth
    if args.mlp_dim is not None:
        cfg["model"]["mlp_dim"] = args.mlp_dim
    if args.sigreg_weight is not None:
        cfg["loss"]["sigreg_weight"] = args.sigreg_weight
    if args.weight_decay is not None:
        cfg["train"]["weight_decay"] = args.weight_decay
    if args.tail_weight is not None:
        cfg["loss"]["tail_weight"] = args.tail_weight
    if args.latent_scale is not None:
        cfg["loss"]["latent_scale"] = args.latent_scale
    if args.var_weight is not None:
        cfg["loss"]["var_weight"] = args.var_weight
    if args.shape_sigreg is not None:
        cfg["loss"]["shape_sigreg"] = bool(args.shape_sigreg)
    tail_w = float(cfg["loss"].get("tail_weight", 0.0))
    var_w = float(cfg["loss"].get("var_weight", 0.0))
    shape_sigreg = bool(cfg["loss"].get("shape_sigreg", True))
    latent_scale = float(cfg["loss"].get("latent_scale", 1.0))

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)

    data, stats = load_data(args.data, args.stats)
    Ntr = len(data["train"]["frames"])
    if args.max_train_samples and Ntr > args.max_train_samples:
        idx = np.random.RandomState(cfg["seed"]).choice(Ntr, args.max_train_samples, replace=False)
        for k in data["train"]:
            data["train"][k] = data["train"][k][idx]
        Ntr = len(idx)
    print(f"[train] train={Ntr} val={len(data['val']['frames'])} target={cfg['model']['target_encoder']} "
          f"enc_depth={cfg['model']['encoder_depth']} pred_depth={cfg['model']['predictor_depth']} "
          f"mlp={cfg['model']['mlp_dim']} device={device}")
    with open(os.path.join(args.out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    model = build_model(cfg, seed=cfg["seed"]).to(device)
    H = cfg["data"]["history_size"]
    target_mode = cfg["model"]["target_encoder"]
    sigreg = SIGReg(**cfg["loss"]["sigreg"]).to(device)
    lam = float(cfg["loss"]["sigreg_weight"])

    train_cfg = cfg["train"]
    bs = int(train_cfg["batch_size"])
    steps_per_epoch = Ntr // bs
    total_steps = steps_per_epoch * int(train_cfg["epochs"])
    warmup = min(int(train_cfg["warmup_steps"]), max(1, total_steps // 10))
    opt = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]),
                            weight_decay=float(train_cfg["weight_decay"]),
                            betas=tuple(train_cfg["betas"]))
    base_lr = float(train_cfg["lr"])

    def lr_at(step):
        if step < warmup:
            return base_lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return base_lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))

    rng = np.random.RandomState(cfg["seed"])
    log_path = os.path.join(args.out, "train_log.jsonl")
    logf = open(log_path, "a")
    best = {"val_pred_mse": 1e9, "epoch": -1}
    t_start = time.time()
    step = 0
    for epoch in range(int(train_cfg["epochs"])):
        model.train()
        perm = rng.permutation(Ntr)
        ep_loss, ep_pred, ep_sig, ep_tail, ep_var, nb = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        for it in range(steps_per_epoch):
            idx = perm[it * bs: (it + 1) * bs]
            x = torch.from_numpy(data["train"]["frames"][idx]).to(device)
            a = torch.from_numpy(data["train"]["actions"][idx]).to(device)
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=(device.type == "cuda")):
                z = model.encode(x[:, :H])
                if target_mode == "ema":
                    with torch.no_grad():
                        z_target = model.encode(x[:, 1:], target=True)
                else:
                    z_target = model.encode(x[:, 1:]).detach()
                pred = model.predict(z * latent_scale, a)
                pred_loss = (pred.float() - z_target.float() * latent_scale).pow(2).mean()
                zf = z.float()
                if shape_sigreg:
                    zstd_d = zf.std(dim=(0, 1), keepdim=True).detach().clamp_min(1e-6)
                    shape_in = zf / zstd_d
                else:
                    shape_in = zf
                sig_loss = sigreg(shape_in.transpose(0, 1))
                var_loss = (zf.std(dim=(0, 1)) - 1.0).pow(2).mean()
                tail_loss = zf.pow(4).mean()
                loss = pred_loss + lam * sig_loss + var_w * var_loss + tail_w * tail_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg["grad_clip"]))
            opt.step()
            if target_mode == "ema":
                decay = min(model.ema_decay, (1.0 + step) / (10.0 + step))
                model.update_target(decay)
            step += 1
            ep_loss += loss.item(); ep_pred += pred_loss.item(); ep_sig += sig_loss.item()
            ep_tail += tail_loss.item(); ep_var += var_loss.item(); nb += 1
        # ---- validation ----
        ev = evaluate(model, sigreg, data["val"], cfg, device, target_mode=target_mode)
        rec = {
            "epoch": epoch, "step": step, "lr": lr,
            "train_loss": ep_loss / nb, "train_pred": ep_pred / nb, "train_sigreg": ep_sig / nb,
            "train_tail": ep_tail / nb, "train_var": ep_var / nb,
            "val_pred_mse": ev["pred_mse"], "val_pred_cos": ev["pred_cos"],
            "val_z_std": ev.get("z_std"), "val_z_max": ev.get("z_max"),
            "val_last_mse": ev["pred_last_mse"], "val_last_cos": ev["pred_last_cos"],
            "val_copy_mse": ev["copy_last_mse"], "val_mean_mse": ev["mean_last_mse"],
            "elapsed_s": time.time() - t_start,
        }
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(f"[epoch {epoch:03d}] loss={rec['train_loss']:.4f} pred={rec['train_pred']:.4f} "
              f"sig={rec['train_sigreg']:.4f} tail={rec['train_tail']:.2f} var={rec['train_var']:.3f} | val_mse={rec['val_pred_mse']:.4f} "
              f"cos={rec['val_pred_cos']:.3f} copy_mse={rec['val_copy_mse']:.4f} "
              f"mean_mse={rec['val_mean_mse']:.4f} z_std={rec['val_z_std']:.3f} z_max={rec['val_z_max']:.1f} ({rec['elapsed_s']:.0f}s)", flush=True)
        if ev["pred_mse"] < best["val_pred_mse"]:
            best = {"val_pred_mse": ev["pred_mse"], "val_pred_cos": ev["pred_cos"], "epoch": epoch}
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch},
                       os.path.join(args.out, "best.pt"))
        torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch},
                   os.path.join(args.out, "last.pt"))
    logf.close()

    # ---- final evaluation with probes ----
    ckpt = torch.load(os.path.join(args.out, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    ev = evaluate(model, sigreg, data["val"], cfg, device, target_mode=target_mode)
    # collect train target latents for the state probe
    model.eval()
    lat_tr, state_tr = [], []
    with torch.no_grad():
        for s in range(0, Ntr, 512):
            x = torch.from_numpy(data["train"]["frames"][s: s + 512]).to(device)
            if target_mode == "ema":
                zt = model.encode(x[:, 1:], target=True)
            else:
                zt = model.encode(x[:, 1:])
            lat_tr.append(zt.reshape(-1, zt.size(-1)).cpu().numpy())
            state_tr.append(data["train"]["states"][s: s + 512, 1:].reshape(-1, 7))
    lat_tr = np.concatenate(lat_tr); state_tr = np.concatenate(state_tr)
    probe = fit_probe(lat_tr, state_tr)
    np.savez(os.path.join(args.out, "probe.npz"), **probe)

    true_state = ev["states_next"]
    state_pred = apply_probe(probe, ev["preds"])
    state_copy = apply_probe(probe, ev["ctx_last"])
    state_target = apply_probe(probe, ev["targets"])
    s_prev = data["val"]["states"][:, 1]  # true state of frame 1 (last observed)
    metrics = {
        "best_epoch": ckpt["epoch"],
        "config": {k: cfg[k] for k in ("data", "model", "loss")},
        "latent": {
            "pred_mse": ev["pred_last_mse"], "pred_cos": ev["pred_last_cos"],
            "copy_mse": ev["copy_last_mse"], "mean_mse": ev["mean_last_mse"],
            "pred_mse_all_tokens": ev["pred_mse"], "pred_cos_all_tokens": ev["pred_cos"],
        },
        "state_probe": {
            "pred": state_metrics(state_pred, true_state),
            "state_keeping_latent": state_metrics(state_copy, true_state),
            "state_keeping_true": state_metrics(s_prev, true_state),
            "target_latent_oracle": state_metrics(state_target, true_state),
        },
        "n_val": int(len(true_state)),
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("[final]", json.dumps(metrics, indent=2))

    # ---- export FHE weights ----
    exp = export_model(model.cpu(), cfg)
    save_export(exp, os.path.join(args.out, "fhe_weights.npz"))
    print(f"[train] saved checkpoint, probe and FHE weights to {args.out}")


if __name__ == "__main__":
    main()
