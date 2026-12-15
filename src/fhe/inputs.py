"""Client-side input preparation: resize/normalise/patch-rearrange/pack.

These are the *only* operations the client performs on its private inputs before
encryption: normalisation, patch re-arrangement and slot packing.  No model
computation (no patch embedding, no encoder) happens on the client.
"""
from __future__ import annotations

import numpy as np

from . import layout


def patchify_frame(frame: np.ndarray, patch_size: int = 8) -> np.ndarray:
    """frame: (C, H, W) -> patches: (P, C*p*p), row-major over patch grid.

    Matches ``TinyJEPA.build_patches`` exactly:
    (C, H/p, p, W/p, p) -> (H/p, W/p, C, p, p) -> (P, C*p*p).
    """
    c, h, w = frame.shape
    p = patch_size
    x = frame.reshape(c, h // p, p, w // p, p)
    x = x.transpose(1, 3, 0, 2, 4)
    return x.reshape((h // p) * (w // p), c * p * p)


def normalize_pixels(frames: np.ndarray, pixel_mean=None, pixel_std=None) -> np.ndarray:
    """frames: (..., 3, H, W) in [0,1] or uint8 -> normalised float64.

    Default: map [0,255] to [-1, 1] (matching training).  If pixel_mean/std are
    given they are applied instead (not used by the default Tiny recipe).
    """
    x = np.asarray(frames, dtype=np.float64)
    if x.max() > 2.0:
        x = x / 255.0
    if pixel_mean is None:
        return x * 2.0 - 1.0
    mean = np.asarray(pixel_mean, dtype=np.float64).reshape(-1, 1, 1)
    std = np.asarray(pixel_std, dtype=np.float64).reshape(-1, 1, 1)
    return (x - mean) / std


def context_to_slots(frames_ctx: np.ndarray, normalize: bool = True) -> np.ndarray:
    """frames_ctx: (H, 3, 32, 32) -> slot vector with patches at encoder blocks.

    The CLS token and positional embeddings are public model constants added by
    the server; they are not part of the client input.
    """
    if normalize:
        frames_ctx = normalize_pixels(frames_ctx)
    vec = layout.zeros()
    H = frames_ctx.shape[0]
    for f in range(min(H, layout.H)):
        patches = patchify_frame(frames_ctx[f])
        for p, blk in enumerate(layout.ENC_PATCH_BLOCKS[f]):
            layout.put_block(vec, blk, patches[p], 0)
    return vec


def actions_to_slots(actions: np.ndarray, packed: bool, B: int, normalize_fn=None) -> np.ndarray:
    """actions: (B, H, 10) (packed) or (H, 10) (single) -> slot vector.

    Values are placed at slots [0, 10) of blocks ``3b+t`` (packed) or ``t``.
    """
    a = np.asarray(actions, dtype=np.float64)
    if normalize_fn is not None:
        a = normalize_fn(a)
    vec = layout.zeros()
    if packed:
        assert a.shape[0] == B, a.shape
        for b in range(B):
            for t in range(layout.H):
                layout.put_block(vec, 3 * b + t, a[b, t], 0)
    else:
        for t in range(layout.H):
            layout.put_block(vec, t, a[t], 0)
    return vec
