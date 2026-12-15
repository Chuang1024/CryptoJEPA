"""Generate PushT trajectories with the official LeWM environment and policy.

The official 13.1 GB ``pusht_expert_train.h5.zst`` release decompresses to ~40+ GB,
which does not fit on the 50 GB compute-host disk.  The dataset itself is generated
by ``stable-worldmodel``'s ``swm/PushT-v1`` environment with the built-in
``WeakPolicy(dist_constraint=100)`` (documented in the upstream repo as the "weak
expert" collection policy).  This script runs exactly that environment and policy
(``swm.World.collect``) with fixed seeds and builds the compact datasets used by
CryptoJEPA:

* ``pusht_tiny.npz``      - 32x32 frames, 3-frame / 2-action-chunk samples (train/val)
* ``pusht_lewm_eval.npz`` - 224x224 frames, 4-frame / 3-action-chunk samples for the
                            official LeWorldModel plaintext reproduction
* ``pusht_stats.json``    - action/state/pixel statistics (train split)

Upstream provenance (documented in research/model_analysis.md):
  stable-worldmodel @ commit 7b4c... (cloned 2026-12-15), LeWM @ 8edfeb3.
  env: swm/PushT-v1, WeakPolicy(dist_constraint=100), max_episode_steps=200.

Usage (on the compute host, base python):
    python scripts/collect_pusht.py --out data --episodes 600 --seed 3072 \
        --stablewm-path /root/autodl-tmp/CryptoJEPA/stable-worldmodel
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np


class CompactWriter:
    """World.collect writer: keeps 32x32 frames for all episodes and 224x224 frames
    for a held-out evaluation subset; builds the final sample arrays on close."""

    def __init__(self, out_dir: str, args, env_meta: dict):
        self.out_dir = out_dir
        self.args = args
        self.meta = env_meta
        self.episodes = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def write_episode(self, ep):
        self.episodes.append(ep)

    def write_episodes(self, episodes):
        import torch
        import torch.nn.functional as F

        args = self.args
        t_start = time.time()
        ep_idx = 0
        tiny_eps = []            # list of dicts: frames32, actions, states, proprio, t0_index
        lewm_eps = []            # list of dicts: frames224, actions, states, goal, goal_state
        all_actions, all_states = [], []
        for ep in episodes:
            ep_idx_world = len(self.episodes)  # not used if streaming; assigned below
            self.episodes.append(None)
            pixels = np.stack(ep["pixels"])                  # (T+1,224,224,3) uint8
            actions = np.stack(ep["action"])[: len(pixels) - 1]  # (T,2) float32
            states = np.stack(ep["state"])                   # (T+1,7) float64
            proprio = np.stack(ep["proprio"])                # (T+1,4) float64
            goal = np.stack(ep["goal"])[0]                   # (224,224,3) uint8
            goal_state = np.stack(ep["goal_state"])[0]       # (7,)
            idx = ep_idx_world
            # 32x32 downsample in batches
            x = torch.from_numpy(pixels).permute(0, 3, 1, 2).float()
            x32 = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
            x32 = x32.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
            tiny_eps.append({"frames": x32, "actions": actions, "states": states,
                             "proprio": proprio, "world_idx": idx})
            if idx % args.lewm_every == 0 and len(lewm_eps) < args.max_lewm_episodes:
                lewm_eps.append({"frames": pixels, "actions": actions, "states": states,
                                 "goal": goal, "goal_state": goal_state, "world_idx": idx})
            m = ~np.isnan(actions).any(axis=1)
            all_actions.append(actions[m])
            s = states[1:]
            s = s[~np.isnan(s).any(axis=1)]
            all_states.append(s)
            ep_idx += 1
            if (ep_idx % 50) == 0:
                print(f"[collect] packed {ep_idx} episodes ({time.time()-t_start:.0f}s)", flush=True)

        # ---------------- split episodes ----------------
        n = len(tiny_eps)
        val_ids = {i for i in range(n) if i % 10 == 3}
        lewm_ids = {i for i, e in enumerate(tiny_eps) if e["world_idx"] % args.lewm_every == 0}
        train_ids = [i for i in range(n) if i not in val_ids and i not in lewm_ids]
        val_ids = sorted(val_ids)
        print(f"[collect] episodes={n} train={len(train_ids)} val={len(val_ids)} lewm={len(lewm_ids)}")

        H_skip = 5
        n_steps = 3

        def build_tiny(ids, stride, cap, seed):
            rng = np.random.default_rng(seed)
            starts = []
            for i in ids:
                e = tiny_eps[i]
                T = len(e["frames"]) - 1
                for t0 in range(0, max(0, T - (n_steps - 1) * H_skip), stride):
                    starts.append((i, t0))
            if cap is not None and len(starts) > cap:
                sel = rng.choice(len(starts), size=cap, replace=False)
                sel.sort()
                starts = [starts[k] for k in sel]
            N = len(starts)
            frames = np.zeros((N, n_steps, 32, 32, 3), dtype=np.uint8)
            actions = np.zeros((N, n_steps - 1, H_skip * 2), dtype=np.float32)
            states = np.zeros((N, n_steps, 7), dtype=np.float32)
            proprio = np.zeros((N, n_steps, 4), dtype=np.float32)
            ep_arr = np.zeros((N,), dtype=np.int32)
            t_arr = np.zeros((N,), dtype=np.int32)
            for j, (i, t0) in enumerate(starts):
                e = tiny_eps[i]
                idxs = [t0 + k * H_skip for k in range(n_steps)]
                frames[j] = e["frames"][idxs]
                for k in range(n_steps - 1):
                    a0 = idxs[k]
                    actions[j, k] = np.nan_to_num(e["actions"][a0:a0 + H_skip], nan=0.0).reshape(-1)
                states[j] = e["states"][idxs]
                proprio[j] = e["proprio"][idxs]
                ep_arr[j] = e["world_idx"]
                t_arr[j] = t0
            return frames, actions, states, proprio, ep_arr, t_arr

        tr = build_tiny(train_ids, args.stride, args.max_train_samples, args.seed)
        va = build_tiny(val_ids, args.stride, args.max_val_samples, args.seed + 1)
        np.savez(os.path.join(self.out_dir, "pusht_tiny.npz"),
                 train_frames=tr[0], train_actions=tr[1], train_states=tr[2],
                 train_proprio=tr[3], train_ep=tr[4], train_t=tr[5],
                 val_frames=va[0], val_actions=va[1], val_states=va[2],
                 val_proprio=va[3], val_ep=va[4], val_t=va[5])
        print(f"[collect] wrote pusht_tiny.npz train={tr[0].shape} val={va[0].shape}", flush=True)

        # ---------------- LeWM 224x224 eval subset ----------------
        rng = np.random.default_rng(args.seed + 2)
        cand = []
        for e in lewm_eps:
            T = len(e["frames"]) - 1
            for t0 in range(0, max(0, T - 3 * H_skip), 10):
                cand.append((e, t0))
        rng.shuffle(cand)
        cand = cand[: args.num_lewm_eval]
        N = len(cand)
        le_frames = np.zeros((N, 4, 224, 224, 3), dtype=np.uint8)
        le_actions = np.zeros((N, 3, H_skip * 2), dtype=np.float32)
        le_states = np.zeros((N, 4, 7), dtype=np.float32)
        le_goal = np.zeros((N, 224, 224, 3), dtype=np.uint8)
        le_goal_state = np.zeros((N, 7), dtype=np.float32)
        le_ep = np.zeros((N,), dtype=np.int32)
        le_t = np.zeros((N,), dtype=np.int32)
        for j, (e, t0) in enumerate(cand):
            idxs = [t0 + k * H_skip for k in range(4)]
            le_frames[j] = e["frames"][idxs]
            for k in range(3):
                a0 = idxs[k]
                le_actions[j, k] = np.nan_to_num(e["actions"][a0:a0 + H_skip], nan=0.0).reshape(-1)
            le_states[j] = e["states"][idxs]
            le_goal[j] = e["goal"]
            le_goal_state[j] = e["goal_state"]
            le_ep[j] = e["world_idx"]
            le_t[j] = t0
        np.savez(os.path.join(self.out_dir, "pusht_lewm_eval.npz"),
                 frames=le_frames, actions=le_actions, states=le_states,
                 goal=le_goal, goal_state=le_goal_state, ep=le_ep, t=le_t)
        print(f"[collect] wrote pusht_lewm_eval.npz {le_frames.shape}", flush=True)

        # ---------------- statistics (train split) ----------------
        a_all = np.concatenate(all_actions)
        a_all = a_all[~np.isnan(a_all).any(axis=1)]
        s_all = np.concatenate(all_states)
        s_all = s_all[~np.isnan(s_all).any(axis=1)]
        pix = tr[0].astype(np.float32) / 255.0
        stats = {
            "frameskip": H_skip,
            "action_mean": a_all.mean(0).tolist(),
            "action_std": (a_all.std(0) + 1e-6).tolist(),
            "state_mean": s_all.mean(0).tolist(),
            "state_std": (s_all.std(0) + 1e-6).tolist(),
            "pixel_mean": pix.mean((0, 1, 2, 3)).tolist(),
            "pixel_std": (pix.std((0, 1, 2, 3)) + 1e-6).tolist(),
            "tiny_size": 32,
            "source": "regenerated with stable-worldmodel swm/PushT-v1 + WeakPolicy(dist_constraint=100) using World.collect",
            "seed": args.seed,
            "episodes": n,
            "train_episodes": len(train_ids),
            "val_episodes": len(val_ids),
            "lewm_eval_episodes": len(lewm_ids),
            "val_episode_ids": [int(tiny_eps[i]["world_idx"]) for i in val_ids],
        }
        with open(os.path.join(self.out_dir, "pusht_stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
        print(f"[collect] wrote pusht_stats.json ({time.time()-t_start:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--stablewm-path", default="/root/autodl-tmp/CryptoJEPA/stable-worldmodel")
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=3072)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-train-samples", type=int, default=30000)
    ap.add_argument("--max-val-samples", type=int, default=3000)
    ap.add_argument("--lewm-every", type=int, default=15)
    ap.add_argument("--max-lewm-episodes", type=int, default=40)
    ap.add_argument("--num-lewm-eval", type=int, default=128)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    import sys
    sys.path.insert(0, args.stablewm_path)
    import stable_worldmodel as swm
    from stable_worldmodel.envs.pusht import WeakPolicy

    print(f"[collect] building swm/PushT-v1 (num_envs={args.num_envs}, max_steps={args.max_steps})")
    world = swm.World("swm/PushT-v1", num_envs=args.num_envs,
                      max_episode_steps=args.max_steps,
                      image_shape=(224, 224), render_mode="rgb_array")
    world.set_policy(WeakPolicy(dist_constraint=100))
    writer = CompactWriter(args.out, args, env_meta={})
    t0 = time.time()
    world.collect(writer=writer, episodes=args.episodes, seed=args.seed, progress=True)
    print(f"[collect] collection done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
