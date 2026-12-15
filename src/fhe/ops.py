"""Homomorphic operators for CryptoJEPA-Tiny (FIXEDMANUAL, duplicated-state layout).

Rotation convention: ``R_s(x)[i] = x[(i+s) mod M]`` (= ``EvalRotate(ct, +s)``).

Normalisation: raw ``mul_pt`` / ``mul_ct`` / ``square`` produce a noise-degree-2
ciphertext (no multiplicative level consumed); ``rescale`` normalises it and
consumes one level.  All operators below return *normal* ciphertexts and perform
their own batched rescales, so levels are fully deterministic:

* cyclic linear layer: 64 raw ct-pt products summed, 8 sub-rescales (one per
  giant step, needed because rotations of unrescaled ciphertexts are not
  supported in FIXEDMANUAL), 1 output level;
* two-sided linear layer: 8+8 sub-rescales, 1 output level;
* attention: QKV (1 level), QK + rescale (1), square + rescale (1), AV + rescale
  (1) = 4 levels;
* MLP: 3 levels.

See docs/design.md for the full level budget.
"""
from __future__ import annotations

import numpy as np

from . import layout
from .layout import D, L, M, STATE_W


def _tile_block(dblock: np.ndarray) -> np.ndarray:
    return np.tile(dblock, layout.N_BLOCKS)


class CyclicLinearOp:
    """y = W x for d_in = 64, d_out <= 64; input state must be duplicated [x, x]."""

    def __init__(self, W: np.ndarray, backend):
        W = np.asarray(W, dtype=np.float64)
        self.W = W
        self.d_out, self.d_in = W.shape
        assert self.d_in == 64 and self.d_out <= 64, W.shape
        self.backend = backend
        self.terms = []  # (g, b, plaintext)
        for g in range(8):
            for b in range(8):
                s = 8 * g + b
                dblock = np.zeros(L, dtype=np.float64)
                for i in range(self.d_out):
                    dblock[i] = W[i, (i + s) % 64]
                pblock = np.roll(dblock, 8 * g)  # R_{-8g} D
                self.terms.append((g, b, backend.pt(_tile_block(pblock), 0)))

    def __call__(self, x, bias_pt=None):
        bk = self.backend
        baby = [x] + [bk.rot(x, b) for b in range(1, 8)]
        gs = {}
        for g, b, p in self.terms:
            t = bk.mul_pt(baby[b], p)
            gs[g] = t if g not in gs else bk.add(gs[g], t)
        y = None
        for g in sorted(gs):
            u = bk.rescale(gs[g])
            if g > 0:
                u = bk.rot(u, 8 * g)
            y = u if y is None else bk.add(y, u)
        if bias_pt is not None:
            y = bk.add_pt(y, bias_pt)
        return y


class TwoSidedLinearOp:
    """y = W x for d_in <= 64, d_out <= 64, input support [0, d_in)."""

    def __init__(self, W: np.ndarray, backend):
        W = np.asarray(W, dtype=np.float64)
        self.W = W
        self.d_out, self.d_in = W.shape
        assert self.d_in <= 64 and self.d_out <= 64, W.shape
        self.backend = backend
        self.neg_terms = []
        for g in range((self.d_out + 7) // 8):
            for b in range(8):
                j = 8 * g + b
                if j >= self.d_out:
                    continue
                dblock = np.zeros(L, dtype=np.float64)
                for i in range(self.d_out):
                    k = i - j
                    if 0 <= k < self.d_in:
                        dblock[i] = W[i, k]
                pblock = np.roll(dblock, -8 * g)  # R_{+8g} D
                self.neg_terms.append((g, b, backend.pt(_tile_block(pblock), 0)))
        self.pos_terms = []
        for g in range((self.d_in + 7) // 8):
            for b in range(8):
                j = 8 * g + b
                if j < 1 or j >= self.d_in:
                    continue
                dblock = np.zeros(L, dtype=np.float64)
                for i in range(self.d_out):
                    k = i + j
                    if 0 <= k < self.d_in:
                        dblock[i] = W[i, k]
                pblock = np.roll(dblock, 8 * g)  # R_{-8g} D
                self.pos_terms.append((g, b, backend.pt(_tile_block(pblock), 0)))

    def _pass(self, x, terms, sign: int, baby_sign: int, d_rot: int):
        """One BSGS pass; returns a normal ciphertext."""
        bk = self.backend
        nb = min(7, d_rot)
        baby = [x] + [bk.rot(x, baby_sign * b) for b in range(1, nb + 1)]
        gs = {}
        for g, b, p in terms:
            t = bk.mul_pt(baby[b], p)
            gs[g] = t if g not in gs else bk.add(gs[g], t)
        y = None
        for g in sorted(gs):
            u = bk.rescale(gs[g])
            if g > 0:
                u = bk.rot(u, sign * 8 * g)
            y = u if y is None else bk.add(y, u)
        return y

    def __call__(self, x, bias_pt=None):
        bk = self.backend
        neg = self._pass(x, self.neg_terms, sign=-1, baby_sign=-1, d_rot=self.d_out - 1) \
            if self.neg_terms else None
        pos = self._pass(x, self.pos_terms, sign=+1, baby_sign=+1, d_rot=self.d_in - 1) \
            if self.pos_terms else None
        if neg is None:
            y = pos
        elif pos is None:
            y = neg
        else:
            y = bk.add(neg, pos)
        if bias_pt is not None:
            y = bk.add_pt(y, bias_pt)
        return y


class PatchEmbedOp:
    """192 -> 64 patch embedding: three 64-wide two-sided linear chunks."""

    def __init__(self, W: np.ndarray, backend):
        W = np.asarray(W, dtype=np.float64)
        assert W.shape == (64, 192), W.shape
        self.chunks = [TwoSidedLinearOp(W[:, 64 * c: 64 * (c + 1)], backend) for c in range(3)]
        self.backend = backend

    def __call__(self, x, bias_pt=None):
        bk = self.backend
        y = None
        for c, op in enumerate(self.chunks):
            xc = x if c == 0 else bk.rot(x, 64 * c)
            yc = op(xc)
            y = yc if y is None else bk.add(y, yc)
        if bias_pt is not None:
            y = bk.add_pt(y, bias_pt)
        return y


def duplicate(x, bk):
    """[x] at [0,64) -> [x, x] at [0,128); normal ct, no multiplicative level."""
    return bk.add(x, bk.rot(x, layout.DUP_ROT))


def block_sum(x, bk):
    """64-wide sliding sum on a normal ciphertext; slots [0,64) get sum(p) for [p,p] input."""
    for off in layout.BLOCK_SUM_OFFSETS:
        x = bk.add(x, bk.rot(x, off))
    return x


def quadratic_attention(x, weights: dict, shifts, bias_pts: dict, bk):
    """Causal attention with kernel ``a_ij = (q_i . k_j)^2``.

    Level budget: QKV (+1), QK + rescale (+1), square + rescale (+1),
    AV + rescale (+1) = 4 levels.  ``x`` is the duplicated state at level l;
    returns the duplicated attention output at level l+4.
    """
    Q = duplicate(weights["Wq"](x, bias_pts["bq"]), bk)     # level l+1
    K = duplicate(weights["Wk"](x, bias_pts["bk"]), bk)     # level l+1
    V = weights["Wvf"](x, bias_pts["bvf"])                   # level l+1
    # score product -> rescale -> square -> rescale lands at level l+3
    target = bk.level(V) + 2
    V = bk.burn_to(V, target)
    Y = None
    for s in shifts:
        Kr = K if s == 0 else bk.rot(K, s)
        Vr = V if s == 0 else bk.rot(V, s)
        P = bk.rescale(bk.mul_ct(Q, Kr))       # normal, level l+2
        S = block_sum(P, bk)                   # normal, level l+2
        A = bk.rescale(bk.square(S))           # normal, level l+3
        T = bk.mul_ct(A, Vr)                   # pending, level l+3
        Y = T if Y is None else bk.add(Y, T)
    Y = bk.rescale(Y)                          # normal, level l+4
    Y = bk.add_pt(Y, bias_pts["bo"])
    return duplicate(Y, bk)


def gather_cls(x, masks, bk):
    """Select the CLS states at blocks 16 and 49 and place them at blocks 0,1."""
    m0, m1 = masks
    a = bk.mul_pt(bk.rot(x, layout.GATHER_SHIFTS[0]), m0)
    b = bk.mul_pt(bk.rot(x, layout.GATHER_SHIFTS[1]), m1)
    return bk.rescale(bk.add(a, b))


def replicate_latents(x, bk):
    """Replicate duplicated states (z_0, z_1) at blocks 0,1 to (3b, 3b+1)."""
    for s in layout.REPLICATE_SHIFTS:
        x = bk.add(x, bk.rot(x, s))
    return x
