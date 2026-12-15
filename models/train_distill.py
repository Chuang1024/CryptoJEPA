"""Train CryptoJEPA-Tiny with a frozen LeWorldModel target encoder.

The official LeWorldModel encoder (ViT-tiny, 224x224) is applied offline to the
32x32 Tiny frames upsampled to 224x224; its 192-d latent is projected to 64-d and
normalised to unit RMS (``scripts/build_targets.py``).  These fixed target latents
play the role of the JEPA target encoder: they are non-degenerate and bounded, so
they anchor the latent space and prevent representation collapse while the
FHE-friendly context encoder and predictor are trained.

Losses
------
    z            = Encoder(x_context)                      # (B, H, 64)
    pred         = Predictor(z, ActionEncoder(a))          # (B, H, 64)
    align_loss   = MSE(z,   t_target[:, :H])               # context latents follow LeWM
    pred_loss    = MSE(pred, t_target[:, 1:])              # latent-space prediction
    loss         = pred_loss + align_weight * align_loss

The target encoder is never part of the FHE graph.
"""
from __future__ import annotations

import argparse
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

from models.tiny import build_model  # noqa: E402
from models.export import export_model, save_export  # noqa: E402
from models.train_tiny import fit_probe, apply_probe, state_metrics  # noqa: E402


def load_all(data_path, target_path, stats_path):
    st = json.load(open(stats_path))
    d = np.load(data_path)
    t = np.load(target_path)
    am = np.asarray(st["action_mean"], dtype=np.float32)
    asd = np.asarray(st["action_std"], dtype=np.float32)
    if am.shape[0] == 2:
        am = np.tile(am, 5); asd = np.tile(asd, 5)
    pmean = np.asarray(st["pixel_mean"], dtype=np.float32).reshape(1, 1, 1, 1, 3)
    pstd = np.asarray(st["pixel_std"], dtype=np.float32).reshape(1, 1, 1, 1, 3)
    out = {"stats": st, "am": am, "asd": asd}
    for split in ("train", "val"):
        fr = (d[f"{split}_frames"].astype(np.float32) / 255.0 - pmean) / pstd
        out[split] = {
            "frames": fr.transpose(0, 1, 4, 2, 3).astype(np.float32),   # (N,3,3,32,32)
            "actions": ((d[f"{split}_actions"] - am) / asd).astype(np.float32),
            "states": d[f"{split}_states"].astype(np.float32),
            "latents": t[f"{split}_latents"].astype(np.float32),          # (N,3,64)
            "lewm_pred": t[f"{split}_lewm_pred"].astype(np.float32),      # (N,64)
        }
    return out


@torch.no_grad()
def evaluate(model, data, cfg, device, batch_size=512):
    model.eval()
    H = cfg["data"]["history_size"]
    preds, ctx_last, targets, states_next, lewm_p = [], [], [], [], []
    for s in range(0, len(data["frames"]), batch_size):
        x = torch.from_numpy(data["frames"][s:s + batch_size]).to(device)
        a = torch.from_numpy(data["actions"][s:s + batch_size]).to(device)
        z = model.encode(x[:, :H])
        p = model.predict(z, a)
        preds.append(p[:, -1].cpu().numpy())
        ctx_last.append(z[:, -1].cpu().numpy())
        targets.append(data["latents"][s:s + batch_size, 2])
        states_next.append(data["states"][s:s + batch_size, 2])
        lewm_p.append(data["lewm_pred"][s:s + batch_size])
    return {
        "preds": np.concatenate(preds), "ctx_last": np.concatenate(ctx_last),
        "targets": np.concatenate(targets), "states_next": np.concatenate(states_next),
        "lewm_pred": np.concatenate(lewm_p),
    }


def lat_metrics(p, t):
    err = p - t
    return {
        "mse": float(np.mean(err ** 2)),
        "rel_l2": float(np.mean(np.linalg.norm(err, axis=-1) / (np.linalg.norm(t, axis=-1) + 1e-12))),
        "cosine": float(np.mean(np.sum(p * t, -1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(t, axis=-1) + 1e-12))),
        "max_abs": float(np.max(np.abs(err))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "tiny.yaml"))
    ap.add_argument("--data", default="data/pusht_tiny.npz")
    ap.add_argument("--targets", default="data/pusht_targets.npz")
    ap.add_argument("--stats", default="data/pusht_stats.json")
    ap.add_argument("--out", default="runs/tiny_distill")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--align-weight", type=float, default=1.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--encoder-depth", type=int, default=None)
    ap.add_argument("--predictor-depth", type=int, default=None)
    ap.add_argument("--mlp-dim", type=int, default=None)
    ap.add_argument("--seed", type=int, default=3072)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.encoder_depth is not None:
        cfg["model"]["encoder_depth"] = args.encoder_depth
    if args.predictor_depth is not None:
        cfg["model"]["predictor_depth"] = args.predictor_depth
    if args.mlp_dim is not None:
        cfg["model"]["mlp_dim"] = args.mlp_dim
    cfg["seed"] = args.seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    data = load_all(args.data, args.targets, args.stats)
    Ntr = len(data["train"]["frames"])
    model = build_model(cfg, seed=args.seed).to(device)
    # target encoder is not used in the distillation setup
    model.target_encoder = None
    print(f"[distill] train={Ntr} val={len(data['val']['frames'])} enc={cfg['model']['encoder_depth']} "
          f"pred={cfg['model']['predictor_depth']} mlp={cfg['model']['mlp_dim']} align={args.align_weight}", flush=True)
    with open(os.path.join(args.out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    train = cfg["train"]
    bs = args.batch_size
    epochs = args.epochs
    steps_per_epoch = Ntr // bs
    total_steps = steps_per_epoch * epochs
    warmup = min(500, max(1, total_steps // 10))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))

    rng = np.random.RandomState(args.seed)
    logf = open(os.path.join(args.out, "train_log.jsonl"), "a")
    best = {"val_mse": 1e9, "epoch": -1}
    step = 0
    t_start = time.time()
    for epoch in range(epochs):
        model.train()
        perm = rng.permutation(Ntr)
        agg = {"loss": 0.0, "pred": 0.0, "align": 0.0}
        for it in range(steps_per_epoch):
            idx = perm[it * bs:(it + 1) * bs]
            x = torch.from_numpy(data["train"]["frames"][idx]).to(device)
            a = torch.from_numpy(data["train"]["actions"][idx]).to(device)
            t = torch.from_numpy(data["train"]["latents"][idx]).to(device)
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                z = model.encode(x[:, :2])
                pred = model.predict(z, a)
                align_loss = (z.float() - t[:, :2]).pow(2).mean()
                pred_loss = (pred.float() - t[:, 1:]).pow(2).mean()
                loss = pred_loss + args.align_weight * align_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            step += 1
            agg["loss"] += loss.item(); agg["pred"] += pred_loss.item(); agg["align"] += align_loss.item()
        ev = evaluate(model, data["val"], cfg, device)
        m = lat_metrics(ev["preds"], ev["targets"])
        rec = {
            "epoch": epoch, "step": step, "lr": lr,
            "train_loss": agg["loss"] / steps_per_epoch, "train_pred": agg["pred"] / steps_per_epoch,
            "train_align": agg["align"] / steps_per_epoch,
            "val_mse": m["mse"], "val_cos": m["cosine"], "val_rel_l2": m["rel_l2"],
            "val_copy_mse": float(np.mean((ev["ctx_last"] - ev["targets"]) ** 2)),
            "val_teacher_mse": float(np.mean((ev["lewm_pred"] - ev["targets"]) ** 2)),
            "val_latent_std": float(np.std(ev["preds"])),
            "elapsed_s": time.time() - t_start,
        }
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(f"[epoch {epoch:03d}] loss={rec['train_loss']:.4f} pred={rec['train_pred']:.4f} align={rec['train_align']:.4f} | "
              f"val_mse={rec['val_mse']:.4f} cos={rec['val_cos']:.3f} copy_mse={rec['val_copy_mse']:.4f} "
              f"teacher_mse={rec['val_teacher_mse']:.4f} std={rec['val_latent_std']:.2f} ({rec['elapsed_s']:.0f}s)", flush=True)
        if m["mse"] < best["val_mse"]:
            best = {"val_mse": m["mse"], "val_cos": m["cosine"], "val_rel_l2": m["rel_l2"], "epoch": epoch,
                    **{k: rec[k] for k in ("val_copy_mse", "val_teacher_mse")}}
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "align_weight": args.align_weight},
                       os.path.join(args.out, "best.pt"))
        torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "align_weight": args.align_weight},
                   os.path.join(args.out, "last.pt"))
    logf.close()

    # ---------------- final evaluation + probe + FHE sample export ----------------
    ckpt = torch.load(os.path.join(args.out, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    ev = evaluate(model, data["val"], cfg, device)

    # state probe fitted on *teacher* target latents (train split)
    lat_tr = data["train"]["latents"][:, 1:].reshape(-1, 64)
    st_tr = data["train"]["states"][:, 1:].reshape(-1, 7)
    probe = fit_probe(lat_tr, st_tr)
    np.savez(os.path.join(args.out, "probe.npz"), **probe)
    true_state = ev["states_next"]
    sm, ss = probe["state_mean"], probe["state_std"]

    def probe_state(lat):
        return apply_probe(probe, lat)

    metrics = {
        "run": args.out, "epoch": ckpt["epoch"], "align_weight": args.align_weight,
        "config": {k: cfg[k] for k in ("data", "model", "loss")},
        "n_val": int(len(ev["preds"])),
        "latent": {
            "cryptojepa_tiny_pred": lat_metrics(ev["preds"], ev["targets"]),
            "state_keeping_context_latent": lat_metrics(ev["ctx_last"], ev["targets"]),
            "state_keeping_teacher_latent": lat_metrics(data["val"]["latents"][:, 1], ev["targets"]),
            "teacher_lewm_predictor": lat_metrics(ev["lewm_pred"], ev["targets"]),
            "mean_baseline": lat_metrics(np.broadcast_to(ev["targets"].mean(0, keepdims=True), ev["targets"].shape).copy(), ev["targets"]),
        },
        "state_probe": {
            "cryptojepa_tiny_pred": state_metrics(probe_state(ev["preds"]), true_state),
            "state_keeping_context_latent": state_metrics(probe_state(ev["ctx_last"]), true_state),
            "state_keeping_teacher_latent": state_metrics(probe_state(data["val"]["latents"][:, 1]), true_state),
            "teacher_lewm_predictor": state_metrics(probe_state(ev["lewm_pred"]), true_state),
            "target_latent_oracle": state_metrics(probe_state(ev["targets"]), true_state),
            "state_keeping_true_state": state_metrics(data["val"]["states"][:, 1], true_state),
        },
        "best": best,
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("[final]", json.dumps(metrics["latent"], indent=1))
    print("[state]", json.dumps(metrics["state_probe"], indent=1))

    # FHE test inputs (Experiment 1/2): 16 held-out samples
    rng2 = np.random.default_rng(42)
    n_fhe = 16
    sel = np.sort(rng2.choice(len(ev["preds"]), size=n_fhe, replace=False))
    with torch.no_grad():
        xsel = torch.from_numpy(data["val"]["frames"][sel]).to(device)
        asel = torch.from_numpy(data["val"]["actions"][sel]).to(device)
        zsel = model.encode(xsel[:, :2])
        psel = model.predict(zsel, asel)
    ref_pred = psel[:, -1].cpu().numpy()
    np.savez(os.path.join(args.out, "fhe_eval_samples.npz"),
             frames=data["val"]["frames"][sel][:, :2].astype(np.float32),
             actions=data["val"]["actions"][sel].astype(np.float32),
             ref_pred=ref_pred.astype(np.float32),
             z_target=data["val"]["latents"][sel, 2].astype(np.float32),
             z_ctx_last=zsel[:, -1].cpu().numpy().astype(np.float32),
             teacher_pred=data["val"]["lewm_pred"][sel].astype(np.float32),
             state_prev=data["val"]["states"][sel, 1].astype(np.float32),
             state_next=data["val"]["states"][sel, 2].astype(np.float32),
             val_idx=sel.astype(np.int32))
    print(f"[distill] wrote fhe_eval_samples.npz: N={n_fhe}")

    # FHE ablation sample: one context + B candidate next-actions
    base = int(sel[0])
    H = cfg["data"]["history_size"]
    Hc = data["val"]["frames"][base, :H].copy()
    a0 = data["val"]["actions"][base, 0].copy()
    a1_true = data["val"]["actions"][base, 1].copy()
    B = 32
    a1_cands = np.zeros((B, 10), dtype=np.float32)
    a1_cands[0] = a1_true
    a1_cands[1:] = a1_true[None, :] + rng2.normal(0, 0.5, size=(B - 1, 10)).astype(np.float32)
    acts = np.stack([np.broadcast_to(a0, (B, 10)), a1_cands], axis=1).astype(np.float32)
    with torch.no_grad():
        xb = torch.from_numpy(np.broadcast_to(Hc[None], (B, H, 3, 32, 32)).copy()).to(device)
        ab = torch.from_numpy(acts).to(device)
        zb = model.encode(xb)
        ref_b = model.predict(zb, ab)[:, -1].cpu().numpy()
    np.savez(os.path.join(args.out, "fhe_ablation.npz"),
             frames=Hc.astype(np.float32), actions=acts, ref_pred=ref_b.astype(np.float32),
             base_val_idx=np.array([base], dtype=np.int32))
    print(f"[distill] wrote fhe_ablation.npz: B={B}")

    # FHE weights
    exp = export_model(model.cpu(), cfg)
    save_export(exp, os.path.join(args.out, "fhe_weights.npz"))
    print(f"[distill] saved everything to {args.out}")


if __name__ == "__main__":
    main()
