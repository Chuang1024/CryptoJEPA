"""CKKS slot layout for CryptoJEPA-Tiny (v2: duplicated-state cyclic layout).

One ciphertext holds ``M = 32768`` slots = ``128`` blocks of ``L = 256`` slots.

Token state
-----------
A model vector ``x in R^64`` is stored **duplicated** as ``[x, x]`` in slots
``[0, 128)`` of its token block (slots 128..255 are zero).  The duplication is
what makes the cyclic BSGS linear operator work: for ``s = 0..63``

    (R_{+s} x~)[i] = x~[i+s] = x[(i+s) mod 64]   for i in [0,64)

so ``y[i] = sum_s D_s[i] * (R_{+s} x~)[i]`` with ``D_s[i] = W[i, (i+s) mod 64]``
computes the full matrix-vector product (no wrap ambiguity) using only positive
rotations ``R_{+1..+7}`` and ``R_{+8,+16,...,+56}``, which are shared with the
attention block-sum.

Patch embedding
---------------
A patch is 192 values (8x8x3 RGB), stored in slots ``[0, 192)`` of its block.
Because 192 > 64, the patch embedding uses a two-sided BSGS operator on three
64-wide chunks (chunk c is pre-shifted by ``R_{+64c}``).  The two-sided operator
covers both ``k <= i`` (negative rotations) and ``k > i`` (positive rotations)
and needs no duplication.

Token placement / zero padding (mask-free causal attention)
-----------------------------------------------------------
* encoder: frame f, patch p at block ``33 f + p`` (p=0..15), CLS at ``33 f + 16``;
  causal shifts ``0, -L, ..., -16L``.
* predictor: candidate b, token t at block ``3 b + t`` (t=0,1); block ``3 b + 2``
  is zero padding; causal shift ``0, -L``.
* predicts at blocks ``3b+1`` (packed) or block 1 (single).
* quadratic kernel ``f(s) = s^2`` and squared activation satisfy ``f(0)=0``; bias
  patterns are zero on padding blocks, so padding blocks stay zero in *every*
  layer (no masks needed for the causal structure).
"""
from __future__ import annotations

import numpy as np

# ---- global layout constants -------------------------------------------------
M = 32768          # slots per ciphertext (ring_dim / 2)
L = 256            # slots per token block
N_BLOCKS = M // L  # 128
D = 64             # model dim
STATE_W = 128      # duplicated state width [x, x]

PATCH_DIM = 192    # 8*8*3
NUM_PATCHES = 16   # 4x4 patches on a 32x32 frame
T_ENC = NUM_PATCHES + 1  # + CLS (CLS is last -> causal readout)
FRAME_STRIDE = 33  # 17 tokens + 16 zero pad blocks

H = 2              # history size
STRIDE_PRED = 3    # 2 tokens + 1 zero pad block
B_MAX = 32         # max candidates packed in one predictor ciphertext (96 blocks)

# ---- block indices -----------------------------------------------------------
ENC_BLOCKS = [FRAME_STRIDE * f + p for f in range(H) for p in range(T_ENC)]
ENC_PATCH_BLOCKS = [[FRAME_STRIDE * f + p for p in range(NUM_PATCHES)] for f in range(H)]
ENC_CLS_BLOCKS = [FRAME_STRIDE * f + NUM_PATCHES for f in range(H)]
PRED_BLOCKS = [STRIDE_PRED * b + t for b in range(B_MAX) for t in range(H)]

# ---- rotations ---------------------------------------------------------------
# convention (matches OpenFHE EvalRotate(ct, +s)): R_s(x)[i] = x[(i + s) mod M]
BLOCK_SUM_OFFSETS = [1, 2, 4, 8, 16, 32]           # 6 offsets -> 64-wide dot product
CYCLIC_BABY = [1, 2, 3, 4, 5, 6, 7]
CYCLIC_GIANT = [8 * g for g in range(1, 8)]        # +8 .. +56
PATCH_NEG_BABY = [-1, -2, -3, -4, -5, -6, -7]
PATCH_NEG_GIANT = [-8 * g for g in range(1, 8)]    # -8 .. -56
DUP_ROT = -64                                      # [x] -> [x, x]
CHUNK_SHIFTS = [64, 128]                           # patch-embed chunks
ENC_SHIFTS = [-k * L for k in range(1, T_ENC)]     # -256 .. -4096
PRED_SHIFTS = [-k * L for k in range(1, H)]        # -256
REPLICATE_SHIFTS = [-3 * L, -6 * L, -12 * L, -24 * L, -48 * L]
GATHER_SHIFTS = [16 * L, 48 * L]                   # +4096, +12288


def all_rotation_indices():
    """Union of every rotation index needed by one end-to-end inference."""
    s = set(BLOCK_SUM_OFFSETS)
    s.update(CYCLIC_BABY)
    s.update(CYCLIC_GIANT)
    s.update(PATCH_NEG_BABY)
    s.update(PATCH_NEG_GIANT)
    s.add(DUP_ROT)
    s.update(CHUNK_SHIFTS)
    s.update(ENC_SHIFTS)
    s.update(PRED_SHIFTS)
    s.update(REPLICATE_SHIFTS)
    s.update(GATHER_SHIFTS)
    return sorted(s)


# ---- slot-vector helpers -----------------------------------------------------
def zeros() -> np.ndarray:
    return np.zeros(M, dtype=np.float64)


def put_block(vec: np.ndarray, block: int, values, offset: int = 0):
    """Add ``values`` into slots [offset, offset+len) of ``block``."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    assert offset + len(v) <= L, (offset, len(v))
    vec[block * L + offset: block * L + offset + len(v)] += v


def put_blocks(blocks, values, offset: int = 0) -> np.ndarray:
    """Place the same (or per-block) values into several blocks."""
    vec = zeros()
    for i, b in enumerate(blocks):
        v = values[i] if (isinstance(values, (list, tuple)) and len(values) == len(blocks)) else values
        put_block(vec, b, v, offset)
    return vec


def token_mask(blocks, width: int = STATE_W) -> np.ndarray:
    """1.0 on slots [0, width) of the given blocks, 0 elsewhere."""
    vec = zeros()
    for b in blocks:
        vec[b * L: b * L + width] = 1.0
    return vec


def gather_masks():
    """Masks selecting blocks 0 and 1 (targets of the CLS gather)."""
    return token_mask([0]), token_mask([1])


def encode_patches_slots(patches: np.ndarray, frame: int = 0) -> np.ndarray:
    """patches: (16, 192) -> slot vector with patch p in block 33*frame + p."""
    vec = zeros()
    for p, blk in enumerate(ENC_PATCH_BLOCKS[frame]):
        put_block(vec, blk, patches[p], offset=0)
    return vec


def encode_tokens_slots(tokens: np.ndarray, blocks) -> np.ndarray:
    """tokens: (T, D) -> slot vector with state [x, x] placed at the given blocks."""
    vec = zeros()
    for i, b in enumerate(blocks):
        put_block(vec, b, tokens[i], offset=0)
        put_block(vec, b, tokens[i], offset=D)
    return vec


def encode_actions_slots(actions: np.ndarray, blocks) -> np.ndarray:
    """actions: (T, 10) -> slot vector placed at blocks, slots [0,10)."""
    vec = zeros()
    for i, b in enumerate(blocks):
        put_block(vec, b, actions[i], offset=0)
    return vec


def extract_tokens_slots(vec: np.ndarray, blocks, width: int = D) -> np.ndarray:
    return np.stack([vec[b * L: b * L + width] for b in blocks], axis=0)
