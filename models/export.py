"""Export a trained CryptoJEPA-Tiny model to FHE-ready folded numpy weights.

Folding applied at export (all identities are exact):

* score scaling ``1/sqrt(d)`` is folded into the query projection;
* the attention output projection ``W_o`` and the ``1/T`` normalisation are folded
  into the value projection: ``W_v' = (1/T) W_o W_v``, ``b_v' = (1/T) W_o b_v``,
  and ``b_o`` is added after the attention weighted sum;
* predictor input biases ``b_wz``/``b_wa`` and ``b_u`` are merged into ``b_u``;
* patch-embed bias is merged into the patch plaintext pattern at export time
  (see ``src/fhe/model_fhe.py``).

The exported dict contains only numpy arrays (no torch dependency) so the FHE
side can load it in the Python 3.10 OpenFHE environment.
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch

from .tiny import TinyJEPA


def _np(t) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float64).copy()


def _export_block(blk, T: int) -> Dict[str, np.ndarray]:
    attn = blk.attn
    scale = attn.scale  # 1/sqrt(d)
    Wq = _np(attn.q_proj.weight)
    bq = _np(attn.q_proj.bias)
    Wk = _np(attn.k_proj.weight)
    bk = _np(attn.k_proj.bias)
    Wv = _np(attn.v_proj.weight)
    bv = _np(attn.v_proj.bias)
    Wo = _np(attn.o_proj.weight)
    bo = _np(attn.o_proj.bias)
    return {
        "Wq": scale * Wq,               # fold 1/sqrt(d)
        "bq": scale * bq,
        "Wk": Wk,
        "bk": bk,
        "Wvf": (Wo @ Wv) / T,           # fold output projection + 1/T
        "bvf": (Wo @ bv) / T,
        "bo": bo,
        "W1": _np(blk.mlp.fc1.weight),
        "b1": _np(blk.mlp.fc1.bias),
        "W2": _np(blk.mlp.fc2.weight),
        "b2": _np(blk.mlp.fc2.bias),
    }


def export_model(model: TinyJEPA, cfg: dict) -> Dict[str, np.ndarray]:
    """Return a flat dict of numpy arrays in the layout expected by the FHE graph."""
    m = cfg["model"]
    d = cfg["data"]
    T_enc = (d["image_size"] // d["patch_size"]) ** 2 + 1
    H = d["history_size"]
    enc = model.encoder
    exp: Dict[str, np.ndarray] = {
        "meta.image_size": np.array([d["image_size"]]),
        "meta.patch_size": np.array([d["patch_size"]]),
        "meta.history": np.array([H]),
        "meta.dim": np.array([m["model_dim"]]),
        "meta.action_chunk": np.array([d["action_chunk"]]),
        # encoder
        "enc.W_pe": _np(enc.patch_embed.weight),
        "enc.b_pe": _np(enc.patch_embed.bias),
        "enc.pos": _np(enc.pos_embed),
        "enc.cls": _np(enc.cls_token),
        "enc.W_proj": _np(enc.projector.weight),
        "enc.b_proj": _np(enc.projector.bias),
        # action encoder (bias-free)
        "act.W1": _np(model.action_encoder.fc1.weight),
        "act.W2": _np(model.action_encoder.fc2.weight),
        # predictor
        "pred.Wz": _np(model.predictor.w_z.weight),
        "pred.Wa": _np(model.predictor.w_a.weight),
        "pred.bu": _np(model.predictor.b_u),
        "pred.Wout": _np(model.predictor.out_proj.weight),
        "pred.bout": _np(model.predictor.out_proj.bias),
    }
    for i, blk in enumerate(enc.blocks):
        for k, v in _export_block(blk, T_enc).items():
            exp[f"enc.block{i}.{k}"] = v
    for i, blk in enumerate(model.predictor.blocks):
        for k, v in _export_block(blk, H).items():
            exp[f"pred.block{i}.{k}"] = v
    return exp


def save_export(exp: Dict[str, np.ndarray], path: str):
    np.savez(path, **exp)


def load_export(path: str) -> Dict[str, np.ndarray]:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def export_model_from_checkpoint(ckpt_path: str, cfg: dict, out_path: str) -> Dict[str, np.ndarray]:
    from .tiny import build_model

    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model = build_model(cfg)
    model.load_state_dict(state, strict=True)
    model.eval()
    exp = export_model(model, cfg)
    save_export(exp, out_path)
    return exp
