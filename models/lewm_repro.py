"""Official LeWorldModel (LeWM) plaintext reproduction (M1 reference).

Architecture code reproduced from the MIT-licensed upstream repository
``lucas-maes/le-wm`` (commit 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac):
``module.py`` (Attention / FeedForward / ConditionalBlock / Transformer /
Embedder / MLP / ARPredictor) and ``jepa.py`` (JEPA encode/predict).  The ViT
encoder is re-implemented from the HuggingFace ViT weight layout so that the
official ``quentinll/lewm-pusht`` checkpoint (``weights.pt``) loads without the
``stable-pretraining`` dependency.

Inputs / preprocessing follow LeWM: RGB frames resized to 224x224 and normalised
with ImageNet statistics after scaling to [0,1]; action chunks are 5 substeps x
2 dims = 10, z-scored with dataset statistics; history = 3 frames, frameskip 5.

Run on the compute host:
    python models/lewm_repro.py --weights weights.pt --data data/pusht_lewm_eval.npz \
        --stats data/pusht_stats.json --out results/raw/lewm_repro.json \
        --profile research/operator_profile_lewm.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------- #
# ViT encoder (HF ViT weight layout)
# --------------------------------------------------------------------------- #
class ViTBlock(nn.Module):
    def __init__(self, dim=192, heads=3, mlp_dim=768):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        h = self.norm1(x)
        q = self.q(h).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(h).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(h).view(B, N, self.heads, self.head_dim).transpose(1, 2)
        attn = torch.softmax((q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.o(out)
        h = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h)))
        return x


class LeWMViT(nn.Module):
    def __init__(self, image_size=224, patch_size=14, channels=3, dim=192,
                 depth=12, heads=3, mlp_dim=768):
        super().__init__()
        self.patch = nn.Conv2d(channels, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        n = (image_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))
        self.blocks = nn.ModuleList([ViTBlock(dim, heads, mlp_dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B = x.shape[0]
        p = self.patch(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(B, -1, -1), p], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


# --------------------------------------------------------------------------- #
# Upstream LeWM modules (module.py / jepa.py)
# --------------------------------------------------------------------------- #
def modulate(x, shift, scale):
    """AdaLN-zero modulation."""
    return x * (1 + scale) + shift


class SIGReg(torch.nn.Module):
    """Sketch Isotropic Gaussian Regularizer (training only in LeWM; kept for parity)."""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x, causal=True):
        x = self.norm(x)
        drop = self.dropout if self.training else 0.0
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in qkv)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop, is_causal=causal)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.to_out(out)


class ConditionalBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class Block(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, depth, heads, dim_head,
                 mlp_dim, dropout=0.0, block_class=Block):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([])
        self.input_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        self.cond_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        self.output_proj = nn.Linear(hidden_dim, output_dim) if hidden_dim != output_dim else nn.Identity()
        for _ in range(depth):
            self.layers.append(block_class(hidden_dim, heads, dim_head, mlp_dim, dropout))

    def forward(self, x, c=None):
        if hasattr(self, "input_proj"):
            x = self.input_proj(x)
        if c is not None and hasattr(self, "cond_proj"):
            c = self.cond_proj(c)
        for block in self.layers:
            x = block(x) if isinstance(block, Block) else block(x, c)
        x = self.norm(x)
        if hasattr(self, "output_proj"):
            x = self.output_proj(x)
        return x


class Embedder(nn.Module):
    def __init__(self, input_dim=10, smoothed_dim=10, emb_dim=10, mlp_scale=4):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x):
        x = x.float()
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        return self.embed(x)


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=None, norm_fn=nn.LayerNorm, act_fn=nn.GELU):
        super().__init__()
        norm_fn = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn,
            act_fn(),
            nn.Linear(hidden_dim, output_dim or input_dim),
        )

    def forward(self, x):
        return self.net(x)


class ARPredictor(nn.Module):
    def __init__(self, *, num_frames, depth, heads, mlp_dim, input_dim, hidden_dim,
                 output_dim=None, dim_head=64, dropout=0.0, emb_dropout=0.0):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        self.dropout = nn.Dropout(emb_dropout)
        self.transformer = Transformer(input_dim, hidden_dim, output_dim or input_dim,
                                       depth, heads, dim_head, mlp_dim, dropout,
                                       block_class=ConditionalBlock)

    def forward(self, x, c):
        T = x.size(1)
        x = x + self.pos_embedding[:, :T]
        x = self.dropout(x)
        return self.transformer(x, c)


class JEPA(nn.Module):
    def __init__(self, encoder, predictor, action_encoder, projector=None, pred_proj=None):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()

    def encode(self, pixels, action=None):
        """pixels: (B, T, C, H, W) -> emb (B,T,D); optional act_emb."""
        b = pixels.size(0)
        t = pixels.size(1)
        p = rearrange(pixels, "b t ... -> (b t) ...")
        out = self.encoder(p)
        emb = self.projector(out[:, 0])
        emb = rearrange(emb, "(b t) d -> b t d", b=b)
        res = {"emb": emb}
        if action is not None:
            res["act_emb"] = self.action_encoder(action)
        return res

    def predict(self, emb, act_emb):
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        return rearrange(preds, "(b t) d -> b t d", b=emb.size(0))


# --------------------------------------------------------------------------- #
# Loading and analysis
# --------------------------------------------------------------------------- #
def build_lewm() -> JEPA:
    encoder = LeWMViT()
    predictor = ARPredictor(num_frames=3, depth=6, heads=16, mlp_dim=2048,
                            input_dim=192, hidden_dim=192, output_dim=192,
                            dim_head=64, dropout=0.1, emb_dropout=0.0)
    action_encoder = Embedder(input_dim=10, smoothed_dim=10, emb_dim=192, mlp_scale=4)
    projector = MLP(192, 2048, 192, norm_fn=lambda h: nn.BatchNorm1d(h))
    pred_proj = MLP(192, 2048, 192, norm_fn=lambda h: nn.BatchNorm1d(h))
    return JEPA(encoder, predictor, action_encoder, projector, pred_proj)


def _map_encoder_keys(sd, prefix="encoder."):
    out = {}
    for k, v in sd.items():
        if not k.startswith(prefix):
            continue
        kk = k[len(prefix):]
        if kk == "embeddings.cls_token":
            out["cls_token"] = v
        elif kk == "embeddings.position_embeddings":
            out["pos_embed"] = v
        elif kk == "embeddings.patch_embeddings.projection.weight":
            out["patch.weight"] = v
        elif kk == "embeddings.patch_embeddings.projection.bias":
            out["patch.bias"] = v
        elif kk == "layernorm.weight":
            out["norm.weight"] = v
        elif kk == "layernorm.bias":
            out["norm.bias"] = v
        elif kk.startswith("encoder.layer."):
            parts = kk.split(".")
            i = int(parts[2])
            rest = ".".join(parts[3:])
            m = {
                "attention.attention.query.weight": "q.weight",
                "attention.attention.query.bias": "q.bias",
                "attention.attention.key.weight": "k.weight",
                "attention.attention.key.bias": "k.bias",
                "attention.attention.value.weight": "v.weight",
                "attention.attention.value.bias": "v.bias",
                "attention.output.dense.weight": "o.weight",
                "attention.output.dense.bias": "o.bias",
                "intermediate.dense.weight": "fc1.weight",
                "intermediate.dense.bias": "fc1.bias",
                "output.dense.weight": "fc2.weight",
                "output.dense.bias": "fc2.bias",
                "layernorm_before.weight": "norm1.weight",
                "layernorm_before.bias": "norm1.bias",
                "layernorm_after.weight": "norm2.weight",
                "layernorm_after.bias": "norm2.bias",
            }[rest]
            out[f"blocks.{i}.{m}"] = v
        else:
            raise KeyError(kk)
    return out


def load_lewm(weights_path: str, device="cpu") -> JEPA:
    sd = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model = build_lewm()
    enc_sd = _map_encoder_keys(sd)
    enc = LeWMViT()
    enc.load_state_dict(enc_sd, strict=True)
    model.encoder = enc
    rest = {k: v for k, v in sd.items() if not k.startswith("encoder.")}
    res = model.load_state_dict(rest, strict=False)
    missing = [k for k in res.missing_keys if not k.startswith("encoder.")]
    unexpected = [k for k in res.unexpected_keys if not k.startswith("encoder.")]
    # load_state_dict with strict=False will complain about encoder keys; check manually
    own = model.state_dict()
    missing = [k for k in own if k not in rest and not k.startswith("encoder.")]
    unexpected = [k for k in rest if k not in own]
    if missing or unexpected:
        raise RuntimeError(f"LeWM load mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.eval()
    model.to(device)
    return model


def profile_modules(model: JEPA, batch=1, device="cpu"):
    """Return a list of operator records and summary parameter counts."""
    records = []
    hooks = []

    def add_hook(name, module, kind, detail=""):
        def hook(mod, inp, out):
            ins = []
            for x in inp:
                if torch.is_tensor(x):
                    ins.append(list(x.shape))
                elif isinstance(x, (tuple, list)) and x and torch.is_tensor(x[0]):
                    ins.append(list(x[0].shape))
                else:
                    ins.append(str(type(x).__name__))
            outs = list(out.shape) if torch.is_tensor(out) else str(type(out).__name__)
            nparam = sum(p.numel() for p in mod.parameters(recurse=False))
            records.append({"name": name, "module": type(mod).__name__, "kind": kind,
                            "detail": detail, "input_shapes": ins, "output_shape": outs,
                            "params": nparam})
        return module.register_forward_hook(hook)

    for name, m in model.named_modules():
        if isinstance(m, LeWMViT):
            hooks.append(add_hook(name, m, "patch_embed+pos+cls+blocks+LN", "ViT-tiny"))
        elif isinstance(m, ViTBlock):
            hooks.append(add_hook(name, m, "vit_block", "LN-MHSA-res-LN-MLP-res"))
        elif isinstance(m, Embedder):
            hooks.append(add_hook(name, m, "action_encoder", "Conv1d+Linear+SiLU+Linear"))
        elif isinstance(m, ARPredictor):
            hooks.append(add_hook(name, m, "predictor", "pos_emb+6xAdaLN-block"))
        elif isinstance(m, ConditionalBlock) and name.startswith("predictor"):
            hooks.append(add_hook(name, m, "adaln_block", "AdaLN-zero MSA+MLP"))
        elif isinstance(m, Attention) and name.startswith("predictor"):
            hooks.append(add_hook(name, m, "predictor_attention", "causal softmax attention"))
        elif isinstance(m, FeedForward) and name.startswith("predictor"):
            hooks.append(add_hook(name, m, "predictor_ffn", "LayerNorm-Linear-GELU-Linear"))
        elif isinstance(m, MLP):
            hooks.append(add_hook(name, m, "mlp_bn_gelu", "Linear-BatchNorm-GELU-Linear"))
        elif isinstance(m, nn.Conv2d):
            hooks.append(add_hook(name, m, "conv2d", f"{m.kernel_size}"))
        elif isinstance(m, Attention) and isinstance(m.to_qkv, nn.Linear) and m.to_qkv.in_features == 192 and m.heads == 3:
            hooks.append(add_hook(name, m, "vit_attention", "qkv+softmax+out"))

    with torch.no_grad():
        pix = torch.randn(batch, 3, 224, 224, device=device)
        act = torch.randn(batch, 3, 10, device=device)
        # context: 3 frames + 3 action chunks
        enc = model.encoder(pix.expand(3, -1, -1, -1))
        emb = model.projector(enc[:, 0]).unsqueeze(0)
        act_emb = model.action_encoder(act)
        _ = model.predictor(emb, act_emb)
    for h in hooks:
        h.remove()
    return records


def preprocess_frames(frames: np.ndarray, device="cpu") -> torch.Tensor:
    """frames: (N, T, H, W, 3) uint8 -> (N, T, 3, H, W) ImageNet-normalised."""
    x = torch.from_numpy(frames).float() / 255.0
    x = x.permute(0, 1, 4, 2, 3)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)
    return ((x.to(device) - mean) / std)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights.pt")
    ap.add_argument("--data", default="data/pusht_lewm_eval.npz")
    ap.add_argument("--stats", default="data/pusht_stats.json")
    ap.add_argument("--out", default="results/raw/lewm_repro.json")
    ap.add_argument("--profile", default="research/operator_profile_lewm.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    device = torch.device(args.device)

    t0 = time.perf_counter()
    model = load_lewm(args.weights, device=device)
    load_s = time.perf_counter() - t0
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[lewm] loaded checkpoint in {load_s:.2f}s, params={n_params/1e6:.2f}M, device={device}")

    d = np.load(args.data)
    stats = json.load(open(args.stats))
    am = np.asarray(stats["action_mean"], dtype=np.float32)
    asd = np.asarray(stats["action_std"], dtype=np.float32)
    if am.shape[0] == 2:  # legacy 2-dim stats -> repeat over the 5 frameskip substeps
        am = np.tile(am, 5)
        asd = np.tile(asd, 5)
    frames = d["frames"]  # (N,4,224,224,3)
    actions = d["actions"]  # (N,3,10)
    states = d["states"]
    actions_n = (actions - am[None, None, :]) / asd[None, None, :]

    preds, targets, ctx_last = [], [], []
    t_infer = 0.0
    n = len(frames)
    with torch.no_grad():
        for s in range(0, n, args.batch_size):
            fb = preprocess_frames(frames[s:s + args.batch_size], device=device)
            ab = torch.from_numpy(actions_n[s:s + args.batch_size]).float().to(device)
            torch.cuda.synchronize() if device.type == "cuda" else None
            t1 = time.perf_counter()
            out = model.encode(fb, ab)             # emb (B,4,192), act_emb (B,3,192)
            pred3 = model.predict(out["emb"][:, :3], out["act_emb"][:, :3])
            torch.cuda.synchronize() if device.type == "cuda" else None
            t_infer += time.perf_counter() - t1
            preds.append(pred3[:, -1].cpu().numpy())
            targets.append(out["emb"][:, 3].cpu().numpy())
            ctx_last.append(out["emb"][:, 2].cpu().numpy())
    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    ctx_last = np.concatenate(ctx_last)

    def metrics(p, t):
        mse = float(np.mean((p - t) ** 2))
        rel = float(np.mean(np.linalg.norm(p - t, axis=-1) / (np.linalg.norm(t, axis=-1) + 1e-12)))
        cos = float(np.mean(np.sum(p * t, -1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(t, axis=-1) + 1e-12)))
        return {"mse": mse, "rel_l2": rel, "cosine": cos, "max_abs": float(np.max(np.abs(p - t)))}

    res = {
        "checkpoint": args.weights,
        "params": n_params,
        "n_eval": int(n),
        "batch_size": args.batch_size,
        "device": str(device),
        "latency_s_per_batch": t_infer / max(1, math.ceil(n / args.batch_size)),
        "latency_ms_per_sample": 1000.0 * t_infer / n,
        "metrics": {
            "pred_vs_target": metrics(preds, targets),
            "state_keeping_copy": metrics(ctx_last, targets),
            "mean_latent_baseline": metrics(np.broadcast_to(targets.mean(0, keepdims=True), targets.shape).copy(), targets),
        },
    }
    # state probe (5-fold CV ridge regression latent -> standardised 7-d state)
    sm = np.asarray(stats["state_mean"], dtype=np.float32)
    ss = np.asarray(stats["state_std"], dtype=np.float32)
    Y = (states[:, 3] - sm) / ss

    def ridge_fit(X, Y, lam):
        X1 = np.concatenate([X, np.ones((len(X), 1), dtype=X.dtype)], axis=1)
        A = X1.T @ X1 + lam * np.eye(X1.shape[1], dtype=X1.dtype)
        return np.linalg.solve(A, X1.T @ Y)

    def ridge_predict(W, X):
        X1 = np.concatenate([X, np.ones((len(X), 1), dtype=X.dtype)], axis=1)
        return X1 @ W

    X = np.concatenate([targets, np.ones((n, 1), dtype=np.float32)], axis=1)
    fold = np.arange(n) % 5
    pr_probe = np.zeros_like(Y)
    pr_keep = np.zeros_like(Y)
    pr_pred = np.zeros_like(Y)
    Xc = np.concatenate([ctx_last, ctx_last], axis=1)
    Xp = np.concatenate([preds, preds], axis=1)
    lams = [0.1, 1.0, 10.0, 100.0]
    best = {}
    for name, Xf in [("probe", targets), ("copy", ctx_last), ("pred", preds)]:
        scores = []
        for lam in lams:
            pr = np.zeros_like(Y)
            for k in range(5):
                tr = fold != k
                te = fold == k
                W = ridge_fit(Xf[tr], Y[tr], lam)
                pr[te] = ridge_predict(W, Xf[te])
            scores.append((float(np.mean(np.linalg.norm(pr - Y, axis=-1))), lam, pr))
        scores.sort(key=lambda x: x[0])
        best[name] = (scores[0][1], scores[0][0], scores[0][2])
    res["state_probe_cv"] = {
        "note": "5-fold CV ridge probe latent -> standardised 7-d state (frame 3); L2 in standardized state units; lambda chosen by inner CV over {0.1,1,10,100}",
        "lambda": {k: best[k][0] for k in best},
        "target_latent_oracle_l2": best["probe"][1],
        "predicted_latent_l2": best["pred"][1],
        "state_keeping_latent_l2": best["copy"][1],
        "state_keeping_true_state_l2": float(np.mean(np.linalg.norm(((states[:, 2] - sm) / ss) - Y, axis=-1))),
    }

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))

    # operator profile (run on CPU to keep the hook shapes independent of device)
    if args.profile:
        model.to("cpu")
        recs = profile_modules(model, batch=1, device="cpu")
        os.makedirs(os.path.dirname(args.profile) or ".", exist_ok=True)
        import csv
        with open(args.profile, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["name", "module", "kind", "detail", "input_shapes", "output_shape", "params"])
            w.writeheader()
            for r in recs:
                rr = dict(r)
                rr["input_shapes"] = json.dumps(rr["input_shapes"])
                rr["output_shape"] = json.dumps(rr["output_shape"])
                w.writerow(rr)
        print(f"[lewm] wrote operator profile ({len(recs)} modules) to {args.profile}")


if __name__ == "__main__":
    main()
