"""Build the compact PushT datasets used by CryptoJEPA from the official release.

Input : ``pusht_expert_train.h5`` (decompressed from the official
        ``quentinll/lewm-pusht`` release; 1000 episodes x 200 steps, 224x224 RGB,
        columns: pixels, action, proprio, state, ep_len, ep_offset).
Output: ``data/pusht_tiny.npz``      32x32 frames, 3 frames / 2 action chunks
        ``data/pusht_lewm_eval.npz`` 224x224 frames (4 frames / 3 chunks) for the
                                    official LeWM reproduction (M1)
        ``data/pusht_stats.json``    action/state/pixel statistics (train split)

Sampling convention (matches LeWM): a "step" is ``frameskip = 5`` environment
steps.  A Tiny sample is (frame t, frame t+5, frame t+10) with action chunks
``a[t:t+5]`` and ``a[t+5:t+10]`` (2D actions -> 10-d chunks); the target latent
for token t is the latent of the next frame.

Usage (on the compute host):
    python scripts/prepare_pusht.py --h5 <path> --out data --stride 2 --max-samples 40000
"""
from __future__ import annotations

import argparse
import json
import os
import time

import h5py
import numpy as np


def decompress_zst(src: str, dst: str):
    import zstandard

    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"[prep] {dst} exists ({os.path.getsize(dst)/1e9:.1f} GB), skipping decompression")
        return
    print(f"[prep] decompressing {src} -> {dst}")
    t0 = time.time()
    dctx = zstandard.ZstdDecompressor()
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        dctx.copy_stream(fin, fout, read_size=1 << 24, write_size=1 << 24)
    print(f"[prep] decompressed in {time.time()-t0:.1f}s -> {os.path.getsize(dst)/1e9:.1f} GB")


def inspect_h5(h5_path: str):
    with h5py.File(h5_path, "r") as f:
        print("[prep] keys:", list(f.keys()))
        for k in f.keys():
            ds = f[k]
            print(f"  {k}: shape={ds.shape} dtype={ds.dtype}")
        ep_len = f["ep_len"][:]
        ep_off = f["ep_offset"][:]
        print(f"[prep] episodes={len(ep_len)} total_steps={int(ep_len.sum())} "
              f"ep_len min/max={int(ep_len.min())}/{int(ep_len.max())}")
    return ep_len, ep_off


def resize_frames(frames: np.ndarray, size: int) -> np.ndarray:
    """frames: (N, H, W, C) uint8 -> (N, size, size, C) uint8 (area/bilinear)."""
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default="data/pusht_expert_train.h5")
    ap.add_argument("--zst", default="data/pusht_expert_train.h5.zst")
    ap.add_argument("--out", default="data")
    ap.add_argument("--stride", type=int, default=2, help="stride in env steps between sample starts")
    ap.add_argument("--max-samples", type=int, default=40000)
    ap.add_argument("--max-val-samples", type=int, default=4000)
    ap.add_argument("--val-episodes", type=int, default=100)
    ap.add_argument("--tiny-size", type=int, default=32)
    ap.add_argument("--lewm-eval-samples", type=int, default=128)
    ap.add_argument("--seed", type=int, default=3072)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    h5_path = args.h5
    if not os.path.exists(h5_path):
        decompress_zst(args.zst, h5_path)
    ep_len, ep_off = inspect_h5(h5_path)

    rng = np.random.default_rng(args.seed)
    n_ep = len(ep_len)
    perm = rng.permutation(n_ep)
    val_eps = set(int(e) for e in perm[: args.val_episodes])
    train_eps = [int(e) for e in perm[args.val_episodes:]]

    with h5py.File(h5_path, "r") as f:
        pixels = f["pixels"][:]       # (N, H, W, 3) uint8
        action = f["action"][:]       # (N, 2) float32
        state = f["state"][:]         # (N, 7) float32
        proprio = f["proprio"][:]     # (N, 4) float32
        print("[prep] loaded arrays: pixels", pixels.shape, pixels.dtype,
              "action", action.shape, "state", state.shape)

    H_skip = 5
    n_steps = 3  # 3 frames / 2 actions per Tiny sample

    def candidate_starts(ep_ids, stride, cap):
        starts = []
        for e in ep_ids:
            off = int(ep_off[e])
            ln = int(ep_len[e])
            for t0 in range(0, max(0, ln - (n_steps - 1) * H_skip), stride):
                starts.append((e, t0))
        if cap is not None and len(starts) > cap:
            idx = rng.choice(len(starts), size=cap, replace=False)
            idx.sort()
            starts = [starts[i] for i in idx]
        return starts

    t0 = time.time()
    train_starts = candidate_starts(train_eps, args.stride, args.max_samples)
    val_starts = candidate_starts(sorted(val_eps), args.stride, args.max_val_samples)
    print(f"[prep] samples: train={len(train_starts)} val={len(val_starts)}")

    # global action/state stats on train episodes (all steps)
    train_mask = np.zeros(len(action), dtype=bool)
    for e in train_eps:
        off, ln = int(ep_off[e]), int(ep_len[e])
        train_mask[off: off + ln] = True
    a_clean = action[train_mask]
    a_clean = a_clean[~np.isnan(a_clean).any(axis=1)]
    act_mean, act_std = a_clean.mean(0), a_clean.std(0) + 1e-6
    s_clean = state[train_mask]
    s_clean = s_clean[~np.isnan(s_clean).any(axis=1)]
    state_mean, state_std = s_clean.mean(0), s_clean.std(0) + 1e-6
    p_mean, p_std = pixels[train_mask].mean((0, 1, 2)) / 255.0, pixels[train_mask].std((0, 1, 2)) / 255.0
    stats = {
        "frameskip": H_skip,
        "action_mean": act_mean.tolist(),
        "action_std": act_std.tolist(),
        "state_mean": state_mean.tolist(),
        "state_std": state_std.tolist(),
        "pixel_mean": p_mean.tolist(),
        "pixel_std": p_std.tolist(),
        "val_episodes": sorted(int(e) for e in val_eps),
        "train_episodes": int(len(train_eps)),
        "tiny_size": args.tiny_size,
    }
    with open(os.path.join(args.out, "pusht_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    def build(starts, size, resize):
        N = len(starts)
        frames = np.zeros((N, n_steps, size, size, 3), dtype=np.uint8)
        actions = np.zeros((N, n_steps - 1, H_skip * 2), dtype=np.float32)
        states = np.zeros((N, n_steps, 7), dtype=np.float32)
        proprio_out = np.zeros((N, n_steps, 4), dtype=np.float32)
        ep_ids = np.zeros((N,), dtype=np.int32)
        t_idx = np.zeros((N,), dtype=np.int32)
        for i, (e, t) in enumerate(starts):
            off, ln = int(ep_off[e]), int(ep_len[e])
            idx = [off + min(t + k * H_skip, ln - 1) for k in range(n_steps)]
            frames[i] = pixels[idx]
            for k in range(n_steps - 1):
                a0 = off + t + k * H_skip
                chunk = action[a0: a0 + H_skip]
                chunk = np.nan_to_num(chunk, nan=0.0)
                actions[i, k] = chunk.reshape(-1)
            states[i] = state[idx]
            proprio_out[i] = proprio[idx]
            ep_ids[i] = e
            t_idx[i] = t
        if resize:
            bs = 512
            frames_resized = np.zeros((N, n_steps, size, size, 3), dtype=np.uint8)
            for k in range(n_steps):
                for s in range(0, N, bs):
                    frames_resized[s: s + bs, k] = resize_frames(frames[s: s + bs, k], size)
            frames = frames_resized
        return frames, actions, states, proprio_out, ep_ids, t_idx

    # ---- Tiny dataset (32x32) ----
    tr_f, tr_a, tr_s, tr_p, tr_ep, tr_t = build(train_starts, args.tiny_size, resize=True)
    va_f, va_a, va_s, va_p, va_ep, va_t = build(val_starts, args.tiny_size, resize=True)
    np.savez_compressed(
        os.path.join(args.out, "pusht_tiny.npz"),
        train_frames=tr_f, train_actions=tr_a, train_states=tr_s, train_proprio=tr_p,
        train_ep=tr_ep, train_t=tr_t,
        val_frames=va_f, val_actions=va_a, val_states=va_s, val_proprio=va_p,
        val_ep=va_ep, val_t=va_t,
    )
    print(f"[prep] wrote pusht_tiny.npz: train={tr_f.shape} val={va_f.shape} ({time.time()-t0:.0f}s)")

    # ---- LeWM evaluation subset (224x224, 4 frames / 3 chunks) ----
    n_le = 4
    le_starts = []
    for e, t in val_starts:
        if len(le_starts) >= args.lewm_eval_samples:
            break
        off, ln = int(ep_off[e]), int(ep_len[e])
        if t + (n_le - 1) * H_skip < ln:
            le_starts.append((e, t))
    N = len(le_starts)
    le_frames = np.zeros((N, n_le, 224, 224, 3), dtype=np.uint8)
    le_actions = np.zeros((N, n_le - 1, H_skip * 2), dtype=np.float32)
    le_states = np.zeros((N, n_le, 7), dtype=np.float32)
    le_ep = np.zeros((N,), dtype=np.int32)
    le_t = np.zeros((N,), dtype=np.int32)
    for i, (e, t) in enumerate(le_starts):
        off, ln = int(ep_off[e]), int(ep_len[e])
        idx = [off + t + k * H_skip for k in range(n_le)]
        le_frames[i] = pixels[idx]
        for k in range(n_le - 1):
            a0 = off + t + k * H_skip
            le_actions[i, k] = np.nan_to_num(action[a0: a0 + H_skip], nan=0.0).reshape(-1)
        le_states[i] = state[idx]
        le_ep[i] = e
        le_t[i] = t
    np.savez_compressed(
        os.path.join(args.out, "pusht_lewm_eval.npz"),
        frames=le_frames, actions=le_actions, states=le_states, ep=le_ep, t=le_t,
    )
    print(f"[prep] wrote pusht_lewm_eval.npz: {le_frames.shape}")
    print("[prep] done")


if __name__ == "__main__":
    main()
