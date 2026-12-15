"""CryptoJEPA-Tiny: an FHE-friendly Joint-Embedding Predictive Architecture.

This module is the *plaintext reference* for the model that is later evaluated
under CKKS.  Every operation here has an exact homomorphic counterpart in
``src/fhe/``:

* linear layers  -> BSGS ciphertext x plaintext matrix products (no bias in the FHE
                    graph; biases are added as plaintext block patterns)
* activation     -> element-wise square ``x -> x^2``
* attention      -> quadratic kernel ``a_ij = (q_i . k_j / sqrt(d))^2`` with no
                    softmax and no division; ``1/T`` normalisation, ``1/sqrt(d)``
                    score scaling and the output projection ``W_o`` are folded into
                    the value projection at export time
* no LayerNorm, no GELU, no softmax, no exponentiation, no division
* padding blocks in the FHE slot layout are exactly zero and carry zero attention
  weight because ``f(0) = 0``; this is mathematically identical to clipping the
  key set to the real tokens.

Model structure (see docs/design.md):
    enc  : patch embed (192->64) + pos/CLS + causal block(s) + CLS readout -> z
    act  : bias-free MLP 10 -> 32 -> (square) -> 64
    pred : u_t = W_z z_t + W_a a_t + b_u ; causal block(s) ; output linear -> z_hat

The EMA target encoder is a stop-gradient copy of ``enc`` used only for training.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# FHE-friendly latent normalisation: polynomial RMSNorm
# --------------------------------------------------------------------------- #
# q(r) = c0 + c1*r + c2*r^2 with r = mean(x^2), fitted so that sqrt(r)*q(r) is
# close to 1 over a *wide* range r in [0.1, 40] and q stays positive, decreasing
# and bounded on [0, 80] (see research/fhe_feasibility.md).  The wide plateau is
# what keeps the quadratic network stable: a narrow fit diverges for outlier
# tokens and creates a positive feedback loop.  The FHE graph evaluates the
# *same* polynomial, so there is no approximation gap between the plaintext
# reference and the encrypted model.  Cost in CKKS: 1 (square) + 2 (degree-2
# poly) + 1 (x * q) = 4 multiplicative levels.
RMSNORM_COEFFS = (0.618797577, -0.028625668, 0.000450330)


def poly_rmsnorm(x: torch.Tensor, coeffs=RMSNORM_COEFFS) -> torch.Tensor:
    """z = x * (c0 + c1*r + c2*r^2), r = mean(x^2) over the last dimension."""
    c0, c1, c2 = coeffs
    r = x.pow(2).mean(dim=-1, keepdim=True)
    q = c0 + c1 * r + c2 * r.pow(2)
    return x * q


# --------------------------------------------------------------------------- #
# Attention: quadratic kernel, no softmax, no division
# --------------------------------------------------------------------------- #
def _causal_mask(length: int, device) -> torch.Tensor:
    """True where key j may be attended to by query i (lower triangular)."""
    return torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))


class QuadraticCausalAttention(nn.Module):
    """Multi-head-free (single head) causal attention with a squared kernel.

    ``scores = q k^T / sqrt(d)``; ``weights = scores^2`` (causal); ``out = (weights @ v) / T``.
    The ``1/T`` factor and the output projection are folded into the value
    projection at export time; the plaintext forward keeps them explicit so that
    the reference is easy to audit.
    """

    def __init__(self, dim: int = 64, seq_len: int = 17):
        super().__init__()
        self.dim = dim
        self.seq_len = seq_len
        self.scale = 1.0 / math.sqrt(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) -> (B, T, D)."""
        T = x.size(1)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.einsum("bid,bjd->bij", q, k) * self.scale
        scores = scores * _causal_mask(T, x.device)
        weights = scores.square()  # (B, T, T) non-negative; f(0) = 0
        out = torch.einsum("bij,bjd->bid", weights, v) / T
        return self.o_proj(out)


class QuadraticMLP(nn.Module):
    """FFN with a squared activation: Linear(d, h) -> x^2 -> Linear(h, d)."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x).square())


class TinyBlock(nn.Module):
    """Pre-residual-free (no norm) block: x + attn(x); x + mlp(x)."""

    def __init__(self, dim: int, mlp_dim: int, seq_len: int):
        super().__init__()
        self.attn = QuadraticCausalAttention(dim, seq_len)
        self.mlp = QuadraticMLP(dim, mlp_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


# --------------------------------------------------------------------------- #
# SIGReg (from LeWorldModel / LeJEPA)
# --------------------------------------------------------------------------- #
class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian regulariser (Epps-Pulley characteristic function).

    ``forward(proj)`` expects embeddings of shape (T, B, D) (time first), matching
    the upstream LeWM implementation.  Random projections are resampled every call.
    """

    def __init__(self, knots: int = 17, num_proj: int = 1024):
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

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        # proj: (T, B, D)
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device, dtype=proj.dtype)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


# --------------------------------------------------------------------------- #
# Encoder / action encoder / predictor
# --------------------------------------------------------------------------- #
class TinyEncoder(nn.Module):
    """Per-frame visual encoder -> latent z (64-d)."""

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 8,
        in_channels: int = 3,
        num_frames: int = 2,
        dim: int = 64,
        depth: int = 1,
        mlp_dim: int = 128,
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.seq_len = self.num_patches + 1  # patches + CLS (CLS last)
        self.patch_dim = patch_size * patch_size * in_channels
        self.dim = dim
        self.num_frames = num_frames

        self.patch_embed = nn.Linear(self.patch_dim, dim)
        self.pos_embed = nn.Parameter(torch.randn(self.seq_len, dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(dim) * 0.02)
        self.blocks = nn.ModuleList(
            [TinyBlock(dim, mlp_dim, self.seq_len) for _ in range(depth)]
        )
        self.projector = nn.Linear(dim, dim)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """patches: (B, F, P, patch_dim) -> z: (B, F, dim)."""
        B, F, P, _ = patches.shape
        x = self.patch_embed(patches) + self.pos_embed[:P]
        cls = (self.cls_token + self.pos_embed[P]).view(1, 1, 1, -1).expand(B, F, 1, -1)
        x = torch.cat([x, cls], dim=2)  # (B, F, P+1, D)
        x = x.reshape(B * F, self.seq_len, self.dim)
        for blk in self.blocks:
            x = blk(x)
        cls_out = x[:, -1, :]  # CLS token
        z_pre = self.projector(cls_out)
        z = poly_rmsnorm(z_pre)  # FHE-friendly polynomial RMSNorm (unit-RMS latent)
        return z.view(B, F, self.dim)


class TinyActionEncoder(nn.Module):
    """Bias-free action encoder 10 -> 32 -> 64 (square activation)."""

    def __init__(self, action_chunk: int = 10, hidden_dim: int = 32, dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(action_chunk, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(a).square())


class TinyPredictor(nn.Module):
    """Causal latent predictor over H history tokens with additive action context."""

    def __init__(self, dim: int = 64, depth: int = 2, mlp_dim: int = 128, history: int = 2):
        super().__init__()
        self.dim = dim
        self.history = history
        self.w_z = nn.Linear(dim, dim, bias=False)  # biases folded into b_u
        self.w_a = nn.Linear(dim, dim, bias=False)
        self.b_u = nn.Parameter(torch.zeros(dim))
        self.blocks = nn.ModuleList(
            [TinyBlock(dim, mlp_dim, history) for _ in range(depth)]
        )
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, z_hist: torch.Tensor, a_emb: torch.Tensor) -> torch.Tensor:
        """z_hist: (B, H, D); a_emb: (B, H, D) -> z_pred: (B, H, D)."""
        u = self.w_z(z_hist) + self.w_a(a_emb) + self.b_u
        x = u
        for blk in self.blocks:
            x = blk(x)
        x = poly_rmsnorm(x)  # FHE-friendly polynomial RMSNorm before read-out
        return self.out_proj(x)


class TinyJEPA(nn.Module):
    """Full CryptoJEPA-Tiny model (context encoder, EMA target encoder, action
    encoder, predictor)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        m = cfg["model"]
        d = cfg["data"]
        self.dim = m["model_dim"]
        self.history = d["history_size"]
        self.encoder = TinyEncoder(
            image_size=d["image_size"],
            patch_size=d["patch_size"],
            in_channels=d["in_channels"],
            num_frames=self.history,
            dim=m["model_dim"],
            depth=m["encoder_depth"],
            mlp_dim=m["mlp_dim"],
        )
        self.action_encoder = TinyActionEncoder(
            action_chunk=d["action_chunk"],
            hidden_dim=m["action_encoder"]["hidden_dim"],
            dim=m["model_dim"],
        )
        self.predictor = TinyPredictor(
            dim=m["model_dim"],
            depth=m["predictor_depth"],
            mlp_dim=m["mlp_dim"],
            history=self.history,
        )
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.ema_decay = float(m.get("ema_decay", 0.996))

    # -- helpers ----------------------------------------------------------- #
    @torch.no_grad()
    def update_target(self, decay: Optional[float] = None):
        d = self.ema_decay if decay is None else decay
        for pt, pe in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            pt.mul_(d).add_(pe.detach(), alpha=1.0 - d)

    @staticmethod
    def build_patches(frames: torch.Tensor, patch_size: int) -> torch.Tensor:
        """frames: (B, F, C, H, W) normalized -> patches: (B, F, P, patch_dim)."""
        B, F, C, H, W = frames.shape
        p = patch_size
        x = frames.reshape(B * F, C, H // p, p, W // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(B * F, (H // p) * (W // p), C * p * p)
        return x.reshape(B, F, (H // p) * (W // p), C * p * p)

    def encode(self, frames: torch.Tensor, target: bool = False) -> torch.Tensor:
        """frames: (B, F, C, H, W) -> z: (B, F, D)."""
        patches = self.build_patches(frames, self.cfg["data"]["patch_size"])
        enc = self.target_encoder if target else self.encoder
        return enc(patches)

    def encode_patches(self, patches: torch.Tensor, target: bool = False) -> torch.Tensor:
        enc = self.target_encoder if target else self.encoder
        return enc(patches)

    def predict(self, z_hist: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """z_hist: (B, H, D); action: (B, H, A) -> z_pred: (B, H, D)."""
        a_emb = self.action_encoder(action)
        return self.predictor(z_hist, a_emb)

    def forward(self, frames: torch.Tensor, actions: torch.Tensor) -> dict:
        """Training forward.

        frames: (B, H+1, C, H_img, W_img); actions: (B, H, action_chunk).
        Returns latents, target latents and predictions.
        """
        z = self.encode(frames[:, : self.history])  # context latents
        with torch.no_grad():
            z_target = self.encode(frames[:, 1:], target=True)  # targets z_1..z_H
        pred = self.predict(z, actions)
        return {"z": z, "z_target": z_target, "pred": pred}

    @torch.no_grad()
    def infer_from_frames(self, frames: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Plaintext inference: (B, H, C, h, w), (B, H, A) -> z_pred: (B, D)."""
        z = self.encode(frames)
        pred = self.predict(z, actions)
        return pred[:, -1, :]


# --------------------------------------------------------------------------- #
# Weight initialisation and construction helpers
# --------------------------------------------------------------------------- #
def init_weights(model: nn.Module, seed: int = 0) -> None:
    """Kaiming-style init for quadratic-activation networks.

    Inputs are standardised to zero mean / unit variance by the data pipeline, so
    fan-in scaling ``gain / sqrt(fan_in)`` keeps pre-activations O(1).  Squared
    activations are *not* sign-symmetric, so a tiny init (e.g. 0.02) collapses the
    network: the CLS token and squared pre-activations drive the latent to zero and
    the network cannot escape the collapse fixed point.  Residual-producing
    projections use a 0.7 gain.
    """
    g = torch.Generator().manual_seed(seed)
    gains = {
        "q_proj": 0.7, "k_proj": 0.7, "v_proj": 0.7, "o_proj": 0.5,
        ".fc1": 0.7, ".fc2": 0.5, "projector": 0.7, "out_proj": 0.5,
        "w_z": 0.7, "w_a": 0.7, "patch_embed": 1.0,
        "action_encoder.fc1": 0.7, "action_encoder.fc2": 0.7,
    }
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            gain = 1.0
            # longest matching suffix/segment wins (more specific first)
            for key in sorted(gains, key=len, reverse=True):
                if key in name:
                    gain = gains[key]
                    break
            std = gain / math.sqrt(m.in_features)
            with torch.no_grad():
                m.weight.normal_(0.0, std, generator=g)
                if m.bias is not None:
                    m.bias.zero_()
    with torch.no_grad():
        model.encoder.pos_embed.normal_(0.0, 0.1, generator=g)
        model.encoder.cls_token.normal_(0.0, 0.5, generator=g)
        model.predictor.b_u.zero_()
        if hasattr(model, "target_encoder"):
            model.target_encoder.load_state_dict(model.encoder.state_dict())


def build_model(cfg: dict, seed: int = 3072) -> TinyJEPA:
    model = TinyJEPA(cfg)
    init_weights(model, seed=seed)
    return model


if __name__ == "__main__":
    # quick shape smoke test
    import yaml

    with open("configs/tiny.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    m = build_model(cfg)
    B, H = 4, cfg["data"]["history_size"]
    frames = torch.randn(B, H + 1, 3, 32, 32)
    actions = torch.randn(B, H, cfg["data"]["action_chunk"])
    out = m(frames, actions)
    print({k: tuple(v.shape) for k, v in out.items()})
    print("params:", sum(p.numel() for p in m.parameters()))
    print("trainable:", sum(p.numel() for p in m.parameters() if p.requires_grad))
