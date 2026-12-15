"""Slot-level CryptoJEPA-Tiny graph running on a pluggable backend.

The graph is built once from the exported (folded) numpy weights and evaluated
either with ``SimBackend`` (numpy reference) or ``FHEBackend`` (OpenFHE CKKS).
Every plaintext constant (BSGS diagonals, bias patterns, CLS/positional
embeddings, gather masks) is prepared in ``__init__``.

Layout (see ``src/fhe/layout.py`` and ``docs/design.md``):

* token state is duplicated: ``[x, x]`` in slots [0,128) of its block;
* encoder: patch tokens of frame f at blocks ``33f+p`` (p=0..15), CLS at
  ``33f+16``; causal shifts ``0, -L, ..., -16L``;
* gather CLS outputs (blocks 16, 49) into blocks 0, 1; project; duplicate;
* replicate ``(z_0, z_1)`` to blocks ``(3b, 3b+1)`` for B <= 32 candidates;
* action encoder on the same block layout; predictor with additive conditioning
  ``u_t = W_z z_t + W_a a_t + b_u``; two causal blocks; output linear;
* predictions are read at slots [0,64) of blocks ``3b+1`` (packed) or block 1.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import layout
from .layout import D, L, M, STATE_W
from .ops import (
    CyclicLinearOp,
    PatchEmbedOp,
    TwoSidedLinearOp,
    block_sum,
    duplicate,
    gather_cls,
    poly_rmsnorm,
    quadratic_attention,
    replicate_latents,
)


def _pattern(bias: np.ndarray, blocks: List[int], width: int | None = None) -> np.ndarray:
    """Replicate a bias vector on slots [0, len(bias)) of the given blocks."""
    return layout.put_blocks(blocks, bias)


def _count_blocks(exp: Dict[str, np.ndarray], prefix: str) -> int:
    idx = set()
    for k in exp:
        if k.startswith(prefix + ".block"):
            idx.add(int(k.split(".block", 1)[1].split(".")[0]))
    return (max(idx) + 1) if idx else 0


class TinyFHEGraph:
    def __init__(self, exp: Dict[str, np.ndarray], backend, B_max: int = layout.B_MAX,
                 verbose: bool = False):
        self.exp = exp
        self.bk = backend
        self.B_max = B_max
        self.H = int(exp["meta.history"][0]) if "meta.history" in exp else layout.H
        self.n_enc = _count_blocks(exp, "enc")
        self.n_pred = _count_blocks(exp, "pred")
        bk = backend

        # ---------------- linear operators (weights) --------------------------
        self.enc_patch = PatchEmbedOp(exp["enc.W_pe"], bk)
        self.enc_blocks = [self._build_block(f"enc.block{i}") for i in range(self.n_enc)]
        self.enc_proj = CyclicLinearOp(exp["enc.W_proj"], bk)
        self.act_w1 = TwoSidedLinearOp(exp["act.W1"], bk)
        self.act_w2 = TwoSidedLinearOp(exp["act.W2"], bk)
        self.pred_wz = CyclicLinearOp(exp["pred.Wz"], bk)
        self.pred_wa = CyclicLinearOp(exp["pred.Wa"], bk)
        self.pred_blocks = [self._build_block(f"pred.block{i}") for i in range(self.n_pred)]
        self.pred_out = CyclicLinearOp(exp["pred.Wout"], bk)

        self.attn_enc = [self._attn_ops(f"enc.block{i}") for i in range(self.n_enc)]
        self.attn_pred = [self._attn_ops(f"pred.block{i}") for i in range(self.n_pred)]

        # ---------------- plaintext patterns --------------------------------
        enc_blocks = layout.ENC_BLOCKS
        pat = layout.zeros()
        for f in range(layout.H):
            for p, blk in enumerate(layout.ENC_PATCH_BLOCKS[f]):
                layout.put_block(pat, blk, exp["enc.pos"][p] + exp["enc.b_pe"], 0)
            layout.put_block(pat, layout.ENC_CLS_BLOCKS[f],
                             exp["enc.pos"][layout.NUM_PATCHES] + exp["enc.cls"], 0)
        self.enc_patch_bias = bk.pt(pat)

        def block_biases(prefix, blocks):
            return {
                "bq": bk.pt(_pattern(exp[f"{prefix}.bq"], blocks)),
                "bk": bk.pt(_pattern(exp[f"{prefix}.bk"], blocks)),
                "bvf": bk.pt(_pattern(exp[f"{prefix}.bvf"], blocks)),
                "bo": bk.pt(_pattern(exp[f"{prefix}.bo"], blocks)),
                "b1": bk.pt(_pattern(exp[f"{prefix}.b1"], blocks)),
                "b2": bk.pt(_pattern(exp[f"{prefix}.b2"], blocks)),
            }

        self.enc_bias = [block_biases(f"enc.block{i}", enc_blocks) for i in range(self.n_enc)]
        self.enc_proj_bias = bk.pt(_pattern(exp["enc.b_proj"], [0, 1]))
        self.gather_masks = [bk.pt(m) for m in layout.gather_masks()]

        packed_blocks = [3 * b + t for b in range(B_max) for t in range(self.H)]
        single_blocks = [t for t in range(self.H)]
        self.packed_blocks = packed_blocks
        self.single_blocks = single_blocks
        self.pred_bias = {}
        for name, blocks in [("packed", packed_blocks), ("single", single_blocks)]:
            bp = {"bu": bk.pt(_pattern(exp["pred.bu"], blocks)),
                  "bout": bk.pt(_pattern(exp["pred.bout"], blocks))}
            for i in range(self.n_pred):
                bp[str(i)] = block_biases(f"pred.block{i}", blocks)
            self.pred_bias[name] = bp

        self.shifts_enc = [0] + layout.ENC_SHIFTS
        self.shifts_pred = [0] + layout.PRED_SHIFTS

        if verbose:
            print(f"[graph] enc blocks={self.n_enc}, pred blocks={self.n_pred}, B_max={B_max}")

    # ------------------------------------------------------------------ #
    def _build_block(self, prefix: str) -> dict:
        return {
            "W1": CyclicLinearOp(self.exp[f"{prefix}.W1"], self.bk),
            "W2": CyclicLinearOp(self.exp[f"{prefix}.W2"], self.bk),
        }

    def _attn_ops(self, prefix: str) -> dict:
        return {
            "Wq": CyclicLinearOp(self.exp[f"{prefix}.Wq"], self.bk),
            "Wk": CyclicLinearOp(self.exp[f"{prefix}.Wk"], self.bk),
            "Wvf": CyclicLinearOp(self.exp[f"{prefix}.Wvf"], self.bk),
        }

    # ------------------------------------------------------------------ #
    def _mlp(self, x, blk: dict, bias: dict):
        """Quadratic MLP on the duplicated state, returns duplicated output."""
        bk = self.bk
        h = blk["W1"](x, bias["b1"])      # [0,64), level +1
        h = bk.rescale(bk.square(h))      # level +2
        h = duplicate(h, bk)
        m = blk["W2"](h, bias["b2"])      # [0,64), level +3
        return duplicate(m, bk)

    def encode_actions(self, a_ct):
        """Action encoder: input at [0,10) per block -> duplicated state [0,128)."""
        bk = self.bk
        h = self.act_w1(a_ct)             # 10 -> 32, level +1
        h = bk.rescale(bk.square(h))      # level +2
        a_emb = self.act_w2(h)            # 32 -> 64, level +3
        return duplicate(a_emb, bk)

    def encode_context(self, x_ct, replicate: bool = True):
        """Encrypted frames -> context latents (duplicated state).

        If ``replicate`` the result has copies of (z_0, z_1) at blocks (3b, 3b+1)
        for all b=0..31; otherwise at blocks 0,1 only.
        """
        bk = self.bk
        x = self.enc_patch(x_ct)
        x = bk.add_pt(x, self.enc_patch_bias)
        x = duplicate(x, bk)
        for i in range(self.n_enc):
            blk = self.enc_blocks[i]
            bias = self.enc_bias[i]
            attn = quadratic_attention(
                x, self.attn_enc[i], self.shifts_enc,
                {"bq": bias["bq"], "bk": bias["bk"], "bvf": bias["bvf"], "bo": bias["bo"]},
                bk,
            )
            x = bk.add(x, attn)
            x = bk.add(x, self._mlp(x, blk, bias))
        z = gather_cls(x, self.gather_masks, bk)
        z = self.enc_proj(z, self.enc_proj_bias)
        z = poly_rmsnorm(z, bk, duplicated=False)   # FHE-friendly latent RMSNorm (+4 levels)
        z = duplicate(z, bk)
        if replicate:
            z = replicate_latents(z, bk)
        return z

    def predict(self, z_tok, a_emb, layout_name: str):
        """Predictor on tokens already placed in the given layout.

        ``z_tok`` and ``a_emb`` are duplicated states at the token blocks.
        Returns the output ciphertext; predictions at slots [0,64).
        """
        bk = self.bk
        bias = self.pred_bias[layout_name]
        u = bk.add(self.pred_wz(z_tok), self.pred_wa(a_emb))
        u = bk.add_pt(u, bias["bu"])      # [0,64)
        x = duplicate(u, bk)
        for i in range(self.n_pred):
            blk = self.pred_blocks[i]
            bi = bias[str(i)]
            attn = quadratic_attention(
                x, self.attn_pred[i], self.shifts_pred,
                {"bq": bi["bq"], "bk": bi["bk"], "bvf": bi["bvf"], "bo": bi["bo"]},
                bk,
            )
            x = bk.add(x, attn)
            x = bk.add(x, self._mlp(x, blk, bi))
        x = poly_rmsnorm(x, bk, duplicated=True)    # FHE-friendly predictor RMSNorm (+4 levels)
        return self.pred_out(x, bias["bout"])

    # ---- full pipelines ---------------------------------------------------
    def forward_packed(self, x_ct, a_ct):
        """All B candidates in one ciphertext (actions pre-placed at blocks 3b+t)."""
        z = self.encode_context(x_ct, replicate=True)
        a_emb = self.encode_actions(a_ct)
        return self.predict(z, a_emb, "packed")

    def forward_single(self, x_ct, a_ct):
        """Single candidate (actions at blocks 0,1; context not replicated)."""
        z = self.encode_context(x_ct, replicate=False)
        a_emb = self.encode_actions(a_ct)
        return self.predict(z, a_emb, "single")


def extract_predictions(vec: np.ndarray, packed: bool, B: int, dim: int = D) -> np.ndarray:
    """Read predicted latents from a decrypted slot vector -> (B, dim)."""
    if packed:
        blocks = [3 * b + 1 for b in range(B)]
    else:
        blocks = [1]
    return layout.extract_tokens_slots(vec, blocks, width=dim)
