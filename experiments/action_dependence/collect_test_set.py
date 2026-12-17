"""Collect an independent PushT test set with the official stable-worldmodel env/policy.

This follows the original collection pipeline (scripts/collect_pusht.py):
  * env: swm/PushT-v1, image_shape=(224,224), max_episode_steps=200, frameskip=5
  * policy: WeakPolicy(dist_constraint=100)
  * seed allocation: base_seed + 0..num_envs-1 at reset, then sequential seeds
    base_seed+num_envs .. base_seed+episodes-1 on auto-reset (stable_worldmodel World).
  * 32x32 client-side frames are produced with the exact same bilinear downsample
    (torch F.interpolate, clamp(0,255).round()) as scripts/collect_pusht.py.

Differences from the original collection (documented for independence/reproducibility):
  * base_seed is NEW (not 3072, the original 600-episode seed range 3072..3671);
  * the WeakPolicy RNG is explicitly seeded (the original 600-episode run passed
    WeakPolicy(dist_constraint=100) with seed=None -> unseeded policy RNG);
  * every episode's reset seed is recorded from world.envs.seeds, and seed/episode
    overlap with the original range is asserted to be empty;
  * frames are stored at 32x32 (the Tiny input/target resolution); 224x224 frames are
    not retained, so target construction must upsample 32x32 -> 224x224 exactly as
    scripts/build_targets.py does.

Outputs (in --out-dir):
  raw_test.npz            concatenated frames32/actions/states/proprio + offsets
  episode_manifest.json   per-episode reset seed, length, success, offsets, hashes
  collection_log.json     config, git commits, timings, seed-range checks, diagnostics
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np

STABLEWM_DEFAULT = os.environ.get("STABLEWM_PATH", r"D:\DSH\JEPA\stable-worldmodel")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(path: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except Exception as e:
        return f"unavailable: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stablewm-path", default=STABLEWM_DEFAULT)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    os.makedirs(args.out_dir, exist_ok=True)

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    sys.path.insert(0, args.stablewm_path)
    import torch
    import torch.nn.functional as F
    import stable_worldmodel as swm
    from stable_worldmodel.envs.pusht import WeakPolicy

    base_seed = int(cfg["base_seed"])
    episodes = int(cfg["episodes"])
    num_envs = int(cfg["num_envs"])
    max_steps = int(cfg["max_steps"])
    policy_seed = int(cfg["policy"]["seed"])
    dist_constraint = int(cfg["policy"]["dist_constraint"])
    original_range = list(cfg.get("original_seed_range", [3072, 3671]))
    new_range = [base_seed, base_seed + episodes - 1]
    assert new_range[1] < original_range[0] or new_range[0] > original_range[1], (
        f"new seed range {new_range} overlaps original {original_range}"
    )

    world = swm.World(
        cfg["env"], num_envs=num_envs, max_episode_steps=max_steps,
        image_shape=tuple(cfg.get("image_shape", (224, 224))), render_mode="rgb_array",
    )
    policy = WeakPolicy(dist_constraint=dist_constraint, seed=policy_seed)
    world.set_policy(policy)

    buffers = [defaultdict(list) for _ in range(num_envs)]
    episodes_out = []

    def on_step(w, mask):
        for col, data in w.infos.items():
            if col.startswith("_"):
                continue
            if not isinstance(data, (np.ndarray, torch.Tensor)):
                continue
            if data.ndim > 1 and data.shape[1] == 1:
                data = data.squeeze(1) if isinstance(data, torch.Tensor) else np.squeeze(data, axis=1)
            for i in np.where(mask)[0]:
                val = data[i]
                if isinstance(val, torch.Tensor):
                    val = val.detach().cpu().numpy()
                elif isinstance(val, np.ndarray):
                    val = val.copy()
                buffers[i][col].append(val)

    t0 = time.time()
    for env_idx, ep_count in world._run_iter(episodes=episodes, seed=base_seed, options=None, mode="auto", on_step=on_step):
        ep = {k: list(v) for k, v in buffers[env_idx].items()}
        buffers[env_idx].clear()
        if "action" in ep:
            ep["action"].append(ep["action"].pop(0))
        reset_seed = int(world.envs.seeds[env_idx])
        success = bool(world.terminateds[env_idx])
        truncated = bool(world.truncateds[env_idx])
        pixels = np.stack(ep["pixels"])  # (T+1,224,224,3) uint8
        actions = np.stack(ep["action"])  # (T+1,2) float32 (first = reset action; pop/append aligned)
        states = np.stack(ep["state"])  # (T+1,7)
        proprio = np.stack(ep["proprio"])  # (T+1,4)
        actions = actions[: len(pixels) - 1]  # (T,2), same rule as collect_pusht.py
        # exact original 32x32 downsample
        x = torch.from_numpy(pixels).permute(0, 3, 1, 2).float()
        x32 = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
        x32 = x32.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
        ep_rec = {
            "episode_index": int(ep_count),
            "reset_seed": reset_seed,
            "num_frames": int(len(x32)),
            "num_actions": int(len(actions)),
            "success": success,
            "truncated": truncated,
            "nan_actions": int(np.isnan(actions).any(axis=1).sum()),
            "nan_states": int(np.isnan(states).any(axis=1).sum()),
        }
        episodes_out.append({
            "meta": ep_rec, "frames32": x32, "actions": actions.astype(np.float32),
            "states": states.astype(np.float32), "proprio": proprio.astype(np.float32),
        })
        print(
            f"[collect] ep {ep_count+1}/{episodes} seed={reset_seed} steps={len(x32)-1} "
            f"success={success} trunc={truncated} elapsed={time.time()-t0:.1f}s", flush=True,
        )

    # Concatenate arrays and build offsets.
    frames = np.concatenate([e["frames32"] for e in episodes_out], axis=0)
    actions = np.concatenate([e["actions"] for e in episodes_out], axis=0)
    states = np.concatenate([e["states"] for e in episodes_out], axis=0)
    proprio = np.concatenate([e["proprio"] for e in episodes_out], axis=0)
    f_off, a_off = [0], [0]
    for e in episodes_out:
        f_off.append(f_off[-1] + len(e["frames32"]))
        a_off.append(a_off[-1] + len(e["actions"]))
    np.savez(
        os.path.join(args.out_dir, "raw_test.npz"),
        frames32=frames, actions=actions, states=states, proprio=proprio,
        frame_offsets=np.asarray(f_off, dtype=np.int64), action_offsets=np.asarray(a_off, dtype=np.int64),
    )

    # Per-episode hashes + manifest.
    manifest_eps = []
    for e in episodes_out:
        rec = dict(e["meta"])
        rec["frames_sha256"] = hashlib.sha256(e["frames32"].tobytes()).hexdigest()
        rec["actions_sha256"] = hashlib.sha256(e["actions"].tobytes()).hexdigest()
        manifest_eps.append(rec)
    seeds = [r["reset_seed"] for r in manifest_eps]
    assert len(set(seeds)) == len(seeds), "duplicate reset seeds"
    overlap = sorted(set(seeds) & set(range(original_range[0], original_range[1] + 1)))
    assert not overlap, f"seed overlap with original range: {overlap}"

    # Diagnostics (no model, no selection): lengths, success, action/pixel stats.
    action_stats = {
        "raw_mean": actions.mean(0).astype(float).round(6).tolist(),
        "raw_std": actions.std(0).astype(float).round(6).tolist(),
        "min": float(actions.min()), "max": float(actions.max()),
    }
    pixel_stats = {
        "mean_0_255": [round(float(v), 3) for v in frames.reshape(-1, 3).mean(0)],
        "std_0_255": [round(float(v), 3) for v in frames.reshape(-1, 3).std(0)],
        "min": int(frames.min()), "max": int(frames.max()),
    }
    manifest = {
        "config": cfg,
        "episodes": manifest_eps,
        "seed_range": new_range,
        "original_seed_range": original_range,
        "seed_overlap": overlap,
        "all_seeds_unique": True,
        "total_frames": int(len(frames)),
        "total_actions": int(len(actions)),
        "raw_test_npz_sha256": sha256_file(os.path.join(args.out_dir, "raw_test.npz")),
    }
    json.dump(manifest, open(os.path.join(args.out_dir, "episode_manifest.json"), "w"), indent=2)

    log = {
        "config": cfg,
        "env": cfg["env"], "policy": cfg["policy"],
        "base_seed": base_seed, "episodes": episodes, "num_envs": num_envs,
        "max_steps": max_steps,
        "seed_range": new_range, "original_seed_range": original_range,
        "seed_overlap": overlap,
        "episode_seeds": seeds,
        "num_frames": [r["num_frames"] for r in manifest_eps],
        "successes": int(sum(r["success"] for r in manifest_eps)),
        "truncations": int(sum(r["truncated"] for r in manifest_eps)),
        "action_stats_raw": action_stats,
        "pixel_stats_0_255": pixel_stats,
        "stable_worldmodel_commit": git_head(args.stablewm_path),
        "stable_worldmodel_path": args.stablewm_path,
        "cryptojepa_commit": git_head(r"D:\DSH\JEPA\CryptoJEPA"),
        "lewm_commit": "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac",
        "wall_time_s": round(time.time() - t0, 1),
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "note": "New base seed and explicit WeakPolicy seed; same env/policy/downsample as scripts/collect_pusht.py; original run left WeakPolicy RNG unseeded and did not store reset seeds (allocator range 3072..3671 for 600 episodes, num_envs=16).",
    }
    json.dump(log, open(os.path.join(args.out_dir, "collection_log.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in log.items() if k not in ("episode_seeds", "num_frames")}, indent=2))


if __name__ == "__main__":
    main()
