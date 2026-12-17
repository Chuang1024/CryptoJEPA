"""Paired true-vs-donor next-action control on an independent PushT test set.

For each test window (frames x0, x1, x2 at t0, t0+5, t0+10; history chunk a0 =
actions[t0:t0+5]; next chunk a1 = actions[t0+5:t0+10]):

  target  : frozen LeWM encoder latent of x2, projected (seed 2026) and divided by
            the frozen alpha=0.9912 (unit-RMS target space; never refit on new data)
  A       : CryptoJEPA-Tiny prediction from (x0, x1, a0, a1_true)
  B(seed) : same prediction with a1 replaced by a complete next-action chunk from a
            *different* test episode (seeded derangement; donor chunk internal order
            and 10-d structure preserved; only a1 is replaced; a0/x0/x1/target fixed)
  copy    : context-copy baseline z(x1)

Metrics: latent MSE (mean over 64 dims) like the paper. Primary effect:
  Delta = MSE(B) - MSE(A)   (>0: true action lowers next-latent MSE vs donor action)
Per-window/per-permutation metrics are written first; episode-level means average over
windows and permutations; a paired bootstrap over episodes gives the 95% CI.

Also reports prediction difference between A and B (MSE, L2, cosine) so that "action
changes the prediction" is distinguished from "the true action is more accurate".
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.tiny import build_model  # noqa: E402
from models.lewm_repro import IMAGENET_MEAN, IMAGENET_STD, load_lewm  # noqa: E402

HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_windows(manifest, raw, stride, frameskip):
    """Build window index records using the original dataset construction rule:
    frames at t0, t0+fs, t0+2fs; actions chunks actions[t0:t0+fs] and
    actions[t0+fs:t0+2fs]; t0 on a fixed stride grid; no outcome-based selection."""
    foff = raw["frame_offsets"]
    aoff = raw["action_offsets"]
    frames = raw["frames32"]
    actions = raw["actions"]
    windows = []
    ep_meta = []
    skipped = defaultdict(int)
    for ei, ep in enumerate(manifest["episodes"]):
        n = int(ep["num_frames"])
        T = n - 1
        f0 = int(foff[ei])
        a0off = int(aoff[ei])
        # valid if both chunks exist and the target frame exists: t0 + 2*fs <= T
        ts = list(range(0, T - 2 * frameskip + 1, stride)) if T >= 2 * frameskip else []
        ep_windows = []
        for t0 in ts:
            x_idx = [t0, t0 + frameskip, t0 + 2 * frameskip]
            a1_start = t0 + frameskip
            a1_end = a1_start + frameskip
            if any(i >= n for i in x_idx) or a1_end > T or t0 + 2 * frameskip > T:
                skipped["index_out_of_range"] += 1
                continue
            fr = frames[f0 + t0: f0 + t0 + 2 * frameskip + 1]
            ac = actions[a0off + t0: a0off + t0 + 2 * frameskip]
            if fr.shape[0] != 2 * frameskip + 1 or ac.shape[0] != 2 * frameskip:
                skipped["shape_mismatch"] += 1
                continue
            if not np.isfinite(ac).all() or not np.isfinite(fr.astype(np.float32)).all():
                skipped["non_finite"] += 1
                continue
            w = {
                "episode_index": ei,
                "reset_seed": int(ep["reset_seed"]),
                "t0": int(t0),
                "x0": f0 + t0,
                "x1": f0 + t0 + frameskip,
                "x2": f0 + t0 + 2 * frameskip,
                "a1_start": a0off + t0 + frameskip,
            }
            windows.append(w)
            ep_windows.append(len(windows) - 1)
        ep_meta.append({"episode_index": ei, "reset_seed": int(ep["reset_seed"]),
                        "num_frames": n, "windows": ep_windows})
    return windows, ep_meta, dict(skipped)


def make_derangement(n, rng):
    """Random permutation of n episode indices with no fixed point."""
    if n < 2:
        raise ValueError("need at least 2 episodes for donor derangement")
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--teacher-baseline", action="store_true",
                    help="also compute the frozen LeWM predictor baseline on the same windows (diagnostic/alignment)")
    ap.add_argument("--limit-windows", type=int, default=0, help="debug only: use first N windows")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(cfg.get("threads", 8)))
    torch.manual_seed(0)
    t_start = time.time()

    manifest = json.load(open(raw_dir / "episode_manifest.json"))
    raw = np.load(raw_dir / "raw_test.npz")
    stride = int(cfg.get("window", {}).get("stride", 10))
    frameskip = int(cfg.get("frameskip", 5))
    windows, ep_meta, skipped = load_windows(manifest, raw, stride, frameskip)
    if args.limit_windows:
        windows = windows[: args.limit_windows]
        # rebuild ep_meta limited for debug
        keep = {w["episode_index"] for w in windows}
        ep_meta = [e for e in ep_meta if e["episode_index"] in keep]
        for e in ep_meta:
            e["windows"] = [i for i, w in enumerate(windows) if w["episode_index"] == e["episode_index"]]
    included_eps = [e for e in ep_meta if len(e["windows"]) > 0]
    excluded_eps = [e for e in ep_meta if len(e["windows"]) == 0]
    assert len(windows) > 0, "no valid windows"
    N = len(windows)
    print(f"[windows] episodes included={len(included_eps)} excluded={len(excluded_eps)} windows={N} skipped={skipped}", flush=True)

    # ---------------- frozen artifacts ----------------
    cfg_tiny_path = ROOT / "configs" / "tiny.yaml"
    ckpt_path = ROOT / "runs" / "tiny" / "best.pt"
    stats_path = ROOT / "data" / "pusht_stats.json"
    lewm_path = ROOT.parent / "external" / "lewm-hf" / "weights.pt"
    frozen = cfg.get("frozen", {})
    checks = {
        "configs/tiny.yaml": sha256(cfg_tiny_path),
        "runs/tiny/best.pt": sha256(ckpt_path),
        "data/pusht_stats.json": sha256(stats_path),
        "external/lewm-hf/weights.pt": sha256(lewm_path),
    }
    for name, actual in checks.items():
        exp = frozen.get(name)
        if exp is not None and exp != actual:
            raise RuntimeError(f"frozen artifact mismatch for {name}: expected {exp}, got {actual}")
    tiny_cfg = yaml.safe_load(open(cfg_tiny_path))
    stats = json.load(open(stats_path))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if int(ckpt["epoch"]) != int(frozen.get("checkpoint_epoch", ckpt["epoch"])):
        raise RuntimeError("checkpoint epoch mismatch")
    model = build_model(tiny_cfg, seed=int(tiny_cfg.get("seed", 3072)))
    model.target_encoder = None
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    alpha = float(cfg.get("target", {}).get("alpha", 0.9912))
    proj_seed = int(cfg.get("target", {}).get("projection_seed", 2026))
    proj = np.random.default_rng(proj_seed).normal(0.0, 1.0 / np.sqrt(192.0), size=(64, 192)).astype(np.float32)
    proj_t = torch.from_numpy(proj)
    pmean = np.asarray(stats["pixel_mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    pstd = np.asarray(stats["pixel_std"], dtype=np.float32).reshape(1, 3, 1, 1)
    am = np.asarray(stats["action_mean"], dtype=np.float32)
    asd = np.asarray(stats["action_std"], dtype=np.float32)
    if am.shape[0] == 2:  # legacy 2-d stats format; current stats are already 10-d
        am = np.tile(am, 5); asd = np.tile(asd, 5)

    # ---------------- tensors for windows ----------------
    frames32 = raw["frames32"]
    actions_raw = raw["actions"]
    x_ctx_raw = np.stack([frames32[[w["x0"] for w in windows]], frames32[[w["x1"] for w in windows]]], axis=1)  # (N,2,32,32,3)
    x_tgt_raw = frames32[[w["x2"] for w in windows]]  # (N,32,32,3)
    a_raw = np.stack([actions_raw[[w["a1_start"] - frameskip + k for w in windows]] for k in range(2 * frameskip)], axis=1)  # (N,10,2)
    a_raw = a_raw.reshape(N, 2, frameskip * 2)  # (N,2,10): [a0, a1_true]
    a_norm = ((a_raw - am.reshape(1, 1, -1)) / asd.reshape(1, 1, -1)).astype(np.float32)
    x_ctx_norm = x_ctx_raw.astype(np.float32) / 255.0
    x_ctx_norm = (x_ctx_norm.transpose(0, 1, 4, 2, 3) - pmean.reshape(1, 1, 3, 1, 1)) / pstd.reshape(1, 1, 3, 1, 1)
    x_ctx_norm = x_ctx_norm.astype(np.float32)

    # target latent: 32x32 uint8 -> [0,1] -> 224x224 (bilinear) -> ImageNet norm -> LeWM encoder -> proj / alpha
    t0 = time.time()
    teacher = load_lewm(str(lewm_path), device="cpu")
    target_lat = np.zeros((N, 64), dtype=np.float32)
    bs = int(cfg.get("target", {}).get("batch_size", 32))
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    with torch.no_grad():
        for s in range(0, N, bs):
            xb = torch.from_numpy(x_tgt_raw[s:s + bs]).permute(0, 3, 1, 2).float() / 255.0
            xb = F.interpolate(xb, size=(224, 224), mode="bilinear", align_corners=False)
            xb = (xb - mean) / std
            o = teacher.encode(xb.unsqueeze(1), None)
            target_lat[s:s + bs] = ((o["emb"][:, 0] @ proj_t.T) / alpha).cpu().numpy()
    print(f"[target] encoded {N} target frames in {time.time()-t0:.1f}s", flush=True)

    # ---------------- student A / context copy ----------------
    z_all = np.zeros((N, 2, 64), dtype=np.float32)
    pred_A = np.zeros((N, 64), dtype=np.float32)
    z_ctx = np.zeros((N, 64), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, N, 256):
            xb = torch.from_numpy(x_ctx_norm[s:s + 256])
            ab = torch.from_numpy(a_norm[s:s + 256])
            z = model.encode(xb)
            p = model.predict(z, ab)[:, -1]
            z_all[s:s + 256] = z.cpu().numpy()
            z_ctx[s:s + 256] = z[:, -1].cpu().numpy()
            pred_A[s:s + 256] = p.cpu().numpy()
    print(f"[student] A predictions in {time.time()-t0:.1f}s", flush=True)

    # ---------------- donor permutations ----------------
    perm_cfg = cfg["permutations"]
    perm_seeds = [int(s) for s in perm_cfg["seeds"]]
    assert len(perm_seeds) == int(perm_cfg["num"]), "permutation seeds/count mismatch"
    ep_ids = [e["episode_index"] for e in included_eps]
    ep_pos = {e["episode_index"]: i for i, e in enumerate(included_eps)}
    donor_pool = {}
    for e in included_eps:
        ws = e["windows"]
        donor_pool[e["episode_index"]] = [windows[i]["t0"] for i in ws]
    mse_A = np.mean((pred_A - target_lat) ** 2, axis=1)
    mse_copy = np.mean((z_ctx - target_lat) ** 2, axis=1)

    # per (window, permutation) records
    B_pred = np.zeros((N, len(perm_seeds), 64), dtype=np.float32)
    donor_records = {}
    t0 = time.time()
    with torch.no_grad():
        for pi, pseed in enumerate(perm_seeds):
            rng_der = np.random.default_rng(pseed)
            # derangement over included episodes
            n_ep = len(included_eps)
            while True:
                perm = rng_der.permutation(n_ep)
                if not np.any(perm == np.arange(n_ep)):
                    break
            donor_map = {ep_ids[i]: ep_ids[int(perm[i])] for i in range(n_ep)}
            aB = a_norm.copy()
            d_eps = np.zeros(N, dtype=np.int32)
            d_seeds = np.zeros(N, dtype=np.int64)
            d_t0 = np.zeros(N, dtype=np.int32)
            for e in included_eps:
                d_ep = donor_map[e["episode_index"]]
                assert d_ep != e["episode_index"], "donor equals focal episode"
                pool = donor_pool[d_ep]
                assert len(pool) > 0
                for wi in e["windows"]:
                    w = windows[wi]
                    rng_w = np.random.default_rng([pseed, int(w["reset_seed"]), int(w["t0"])])
                    dt0 = int(pool[int(rng_w.integers(len(pool)))])
                    donor_ep = next(x for x in included_eps if x["episode_index"] == d_ep)
                    d_off = int(raw["action_offsets"][d_ep])
                    # donor next-action chunk = actions[dt0+frameskip : dt0+2*frameskip]
                    chunk = actions_raw[d_off + dt0 + frameskip: d_off + dt0 + 2 * frameskip]
                    assert chunk.shape == (frameskip, 2) and np.isfinite(chunk).all()
                    aB[wi, 1] = ((chunk.reshape(-1) - am) / asd).astype(np.float32)
                    d_eps[wi] = d_ep
                    d_seeds[wi] = int(donor_ep["reset_seed"])
                    d_t0[wi] = dt0
                    donor_records[(wi, pi)] = {
                        "window_index": wi, "perm_index": pi, "perm_seed": pseed,
                        "donor_episode_index": d_ep, "donor_reset_seed": int(donor_ep["reset_seed"]),
                        "donor_t0": dt0, "donor_action_start": dt0 + frameskip,
                    }
            # predict all windows with this permutation's donor action
            for s in range(0, N, 256):
                zb = torch.from_numpy(z_all[s:s + 256])
                ab = torch.from_numpy(aB[s:s + 256])
                pb = model.predict(zb, ab)[:, -1]
                B_pred[s:s + 256, pi] = pb.cpu().numpy()
            print(f"[donor] perm {pi+1}/{len(perm_seeds)} seed={pseed} done ({time.time()-t0:.1f}s)", flush=True)

    # ---------------- metrics ----------------
    errB = B_pred - target_lat[:, None, :]  # (N,P,64)
    mse_B_perm = np.mean(errB ** 2, axis=2)  # (N,P)
    diff = B_pred - pred_A[:, None, :]  # (N,P,64)
    d_mse = np.mean(diff ** 2, axis=2)  # (N,P)
    d_l2 = np.linalg.norm(diff, axis=2)  # (N,P)
    d_cos = np.sum(pred_A[:, None, :] * B_pred, axis=2) / (
        np.linalg.norm(pred_A, axis=1, keepdims=True) * np.linalg.norm(B_pred, axis=2) + 1e-12)
    rel_B = np.linalg.norm(errB, axis=2) / (np.linalg.norm(target_lat[:, None, :], axis=2) + 1e-12)

    # sanity: donor episode != focal for every record
    bad = 0
    for rec in donor_records.values():
        w = windows[rec["window_index"]]
        if rec["donor_episode_index"] == w["episode_index"]:
            bad += 1
    assert bad == 0, f"{bad} donor records from same episode"
    identical_chunks = 0
    for rec in donor_records.values():
        w = windows[rec["window_index"]]
        chunk_d = actions_raw[int(raw["action_offsets"][rec["donor_episode_index"]]) + rec["donor_action_start"]:
                              int(raw["action_offsets"][rec["donor_episode_index"]]) + rec["donor_action_start"] + frameskip]
        chunk_f = actions_raw[w["a1_start"]: w["a1_start"] + frameskip]
        if np.allclose(chunk_d, chunk_f):
            identical_chunks += 1

    # write per (window, perm) metrics
    perm_rows = []
    for wi, w in enumerate(windows):
        for pi, pseed in enumerate(perm_seeds):
            rec = donor_records[(wi, pi)]
            perm_rows.append({
                "window_index": wi, "episode_index": w["episode_index"], "reset_seed": w["reset_seed"],
                "t0": w["t0"], "perm_index": pi, "perm_seed": pseed,
                "donor_episode_index": rec["donor_episode_index"],
                "donor_reset_seed": rec["donor_reset_seed"], "donor_t0": rec["donor_t0"],
                "mse_A": float(mse_A[wi]), "mse_B": float(mse_B_perm[wi, pi]),
                "delta": float(mse_B_perm[wi, pi] - mse_A[wi]),
                "pred_AB_mse": float(d_mse[wi, pi]), "pred_AB_l2": float(d_l2[wi, pi]),
                "pred_AB_cosine": float(d_cos[wi, pi]), "rel_l2_B": float(rel_B[wi, pi]),
            })
    with open(out_dir / "per_window_per_perm_metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(perm_rows[0].keys()))
        wr.writeheader(); wr.writerows(perm_rows)

    # per-window summary (mean over permutations)
    win_rows = []
    for wi, w in enumerate(windows):
        win_rows.append({
            "window_index": wi, "episode_index": w["episode_index"], "reset_seed": w["reset_seed"],
            "t0": w["t0"], "x0_frame": w["x0"], "x1_frame": w["x1"], "x2_frame": w["x2"],
            "a1_action_row": w["a1_start"],
            "mse_A": float(mse_A[wi]), "mse_B_mean": float(mse_B_perm[wi].mean()),
            "mse_B_min": float(mse_B_perm[wi].min()), "mse_B_max": float(mse_B_perm[wi].max()),
            "delta_mean": float(mse_B_perm[wi].mean() - mse_A[wi]),
            "mse_copy": float(mse_copy[wi]),
            "pred_AB_mse_mean": float(d_mse[wi].mean()), "pred_AB_l2_mean": float(d_l2[wi].mean()),
            "pred_AB_cosine_mean": float(d_cos[wi].mean()),
            "n_perms": len(perm_seeds),
        })
    with open(out_dir / "per_window_metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(win_rows[0].keys()))
        wr.writeheader(); wr.writerows(win_rows)

    # episode-level metrics (equal weight per episode; mean over windows & permutations)
    ep_rows = []
    for e in included_eps:
        ws = np.array(e["windows"], dtype=int)
        row = {
            "episode_index": e["episode_index"], "reset_seed": e["reset_seed"],
            "num_frames": e["num_frames"], "n_windows": int(len(ws)),
            "mse_A": float(mse_A[ws].mean()),
            "mse_B": float(mse_B_perm[ws].mean()),
            "delta": float(mse_B_perm[ws].mean() - mse_A[ws].mean()),
            "mse_copy": float(mse_copy[ws].mean()),
            "pred_AB_mse": float(d_mse[ws].mean()),
            "pred_AB_l2": float(d_l2[ws].mean()),
            "pred_AB_cosine": float(d_cos[ws].mean()),
            "frac_windows_A_better": float(np.mean(mse_A[ws] < mse_B_perm[ws].mean(axis=1))),
            "mse_A_minus_copy": float(mse_A[ws].mean() - mse_copy[ws].mean()),
            "delta_rel_to_A": float((mse_B_perm[ws].mean() - mse_A[ws].mean()) / (mse_A[ws].mean() + 1e-12)),
        }
        ep_rows.append(row)
    with open(out_dir / "per_episode_metrics.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(ep_rows[0].keys()))
        wr.writeheader(); wr.writerows(ep_rows)

    # optional LeWM teacher predictor baseline (alignment / positive-control diagnostic).
    # Cache the teacher context embeddings once; for every donor permutation only the
    # action embedding + predictor run, which is cheap.
    teacher_baseline = None
    if args.teacher_baseline:
        t0 = time.time()
        emb_ctx = np.zeros((N, 2, 192), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, N, 32):
                xb = torch.from_numpy(x_ctx_raw[s:s + 32]).permute(0, 1, 4, 2, 3).float() / 255.0
                xb = F.interpolate(xb.reshape(-1, 3, 32, 32), size=(224, 224), mode="bilinear", align_corners=False).reshape(-1, 2, 3, 224, 224)
                xb = (xb - mean) / std
                emb_ctx[s:s + 32] = teacher.encode(xb, None)["emb"].cpu().numpy()

        def teacher_predict_all(a_norm_batch):
            out = np.zeros((N, 64), dtype=np.float32)
            with torch.no_grad():
                for s in range(0, N, 32):
                    emb = torch.from_numpy(emb_ctx[s:s + 32])
                    act = teacher.action_encoder(torch.from_numpy(a_norm_batch[s:s + 32]))
                    p = teacher.predict(emb, act)[:, -1]
                    out[s:s + 32] = ((p @ proj_t.T) / alpha).cpu().numpy()
            return out

        tp = teacher_predict_all(a_norm)
        tp_mse = np.mean((tp - target_lat) ** 2, axis=1)
        tpB = np.zeros((N, len(perm_seeds), 64), dtype=np.float32)
        for pi in range(len(perm_seeds)):
            aB = a_norm.copy()
            for wi in range(N):
                rec = donor_records[(wi, pi)]
                d_off = int(raw["action_offsets"][rec["donor_episode_index"]])
                chunk = actions_raw[d_off + rec["donor_t0"] + frameskip: d_off + rec["donor_t0"] + 2 * frameskip]
                aB[wi, 1] = ((chunk.reshape(-1) - am) / asd).astype(np.float32)
            tpB[:, pi] = teacher_predict_all(aB)
        tpB_mse = np.mean((tpB - target_lat[:, None, :]) ** 2, axis=2)
        ep_tpA, ep_tpB = [], []
        for e in included_eps:
            ws = np.array(e["windows"], dtype=int)
            ep_tpA.append(float(tp_mse[ws].mean())); ep_tpB.append(float(tpB_mse[ws].mean()))
        # paired bootstrap CI for the teacher predictor Delta as well
        tpA_arr = np.array(ep_tpA); tpB_arr = np.array(ep_tpB)
        boot_rng_t = np.random.default_rng(int(cfg["bootstrap"]["seed"]) + 1)
        bidx_t = boot_rng_t.integers(0, len(tpA_arr), size=(int(cfg["bootstrap"]["resamples"]), len(tpA_arr)))
        tdelta = tpB_arr - tpA_arr
        tboot = tdelta[bidx_t].mean(axis=1)
        teacher_baseline = {
            "mse_A_teacher_predictor": float(np.mean(ep_tpA)),
            "mse_B_teacher_predictor": float(np.mean(ep_tpB)),
            "delta_teacher": float(np.mean(ep_tpB) - np.mean(ep_tpA)),
            "delta_teacher_ci95": [float(np.percentile(tboot, 2.5)), float(np.percentile(tboot, 97.5))],
            "frac_episodes_teacher_delta_positive": float(np.mean(tdelta > 0)),
            "elapsed_s": round(time.time() - t0, 1),
            "note": "frozen LeWM predictor (same target space), true vs donor next-action chunk; positive-control/alignment check, not the primary student result",
        }
        print(f"[teacher] baseline {teacher_baseline}", flush=True)

    # ---------------- paired bootstrap over episodes ----------------
    boot_cfg = cfg["bootstrap"]
    n_boot = int(boot_cfg["resamples"])
    boot_seed = int(boot_cfg["seed"])
    metrics = ["delta", "mse_A", "mse_B", "mse_copy", "pred_AB_mse", "pred_AB_l2",
               "pred_AB_cosine", "frac_windows_A_better", "mse_A_minus_copy"]
    arrs = {m: np.array([r[m] for r in ep_rows], dtype=np.float64) for m in metrics}
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, len(ep_rows), size=(n_boot, len(ep_rows)))
    summary = {
        "name": cfg.get("name"),
        "config": cfg,
        "counts": {
            "episodes_generated": len(manifest["episodes"]),
            "episodes_included": len(included_eps),
            "episodes_excluded": len(excluded_eps),
            "excluded_reason": "no valid windows (too short / non-finite)" if excluded_eps else "none",
            "windows": N,
            "windows_per_episode_mean": float(N / len(included_eps)),
            "windows_per_episode_min": int(min(len(e["windows"]) for e in included_eps)),
            "windows_per_episode_max": int(max(len(e["windows"]) for e in included_eps)),
            "skipped_windows": skipped,
            "permutations": len(perm_seeds),
            "donor_chunks_total": N * len(perm_seeds),
            "donor_same_episode_violations": bad,
            "donor_identical_action_chunks": identical_chunks,
        },
        "seeds": {
            "test_base_seed": manifest["config"]["base_seed"],
            "test_episode_seeds": [int(e["reset_seed"]) for e in manifest["episodes"]],
            "policy_seed": manifest["config"]["policy"]["seed"],
            "permutation_seeds": perm_seeds,
            "bootstrap_seed": boot_seed,
            "bootstrap_resamples": n_boot,
            "target_projection_seed": proj_seed,
        },
        "frozen_artifacts": {
            "sha256": checks,
            "alpha": alpha,
            "projection_sha256": hashlib.sha256(proj.tobytes()).hexdigest(),
            "checkpoint_epoch": int(ckpt["epoch"]),
            "fhe_eval_samples_reproduction": "see artifact_verification.json",
            "target_space": "unit-RMS 64-d projection of frozen official LeWM (ViT-tiny) latent of 32x32 frame upsampled to 224x224; alpha=0.9912 frozen, never refit on test",
            "note": "final test target latents are produced only from the new test episodes; no test statistic is used to fit projection or alpha",
        },
        "test_set_diagnostics": {
            "collection_log": "collection_log.json in raw dir",
            "target_rms_mean": float(np.sqrt(np.mean(target_lat ** 2))),
            "target_rms_per_window_min": float(np.sqrt(np.mean(target_lat ** 2, axis=1)).min()),
            "target_rms_per_window_max": float(np.sqrt(np.mean(target_lat ** 2, axis=1)).max()),
            "per_episode_target_rms_mean": float(np.mean([np.sqrt(np.mean(target_lat[np.array(e['windows'])] ** 2)) for e in included_eps])),
            "collection": {k: v for k, v in (json.load(open(raw_dir / "collection_log.json")) if (raw_dir / "collection_log.json").exists() else {}).items()
                           if k in ("action_stats_raw", "pixel_stats_0_255", "successes", "truncations", "seed_range", "episode_seeds", "wall_time_s")},
        },
        "metrics": {},
        "primary_effect": "Delta = MSE(B) - MSE(A); positive = true next action gives lower next-latent MSE than a complete donor action chunk from another test episode. Both A and B are compared against the same observed future target z(x2); B is NOT a counterfactual future.",
        "pairing": "Episodes are the resampling unit; the same resampled episodes are used for A, B, Delta and prediction-difference metrics. Episode-level values are means over that episode's windows and all permutations.",
        "teacher_baseline": teacher_baseline,
        "timing_s": None,
    }
    for m in metrics:
        a = arrs[m]
        boots = a[idx].mean(axis=1)
        summary["metrics"][m] = {
            "episode_mean": float(a.mean()),
            "ci95_low": float(np.percentile(boots, 2.5)),
            "ci95_high": float(np.percentile(boots, 97.5)),
            "bootstrap_se": float(boots.std(ddof=1)),
            "episode_std": float(a.std(ddof=1)),
            "episode_min": float(a.min()),
            "episode_max": float(a.max()),
            "n_episodes": int(len(a)),
        }
    summary["metrics"]["delta"]["frac_episodes_positive"] = float(np.mean(arrs["delta"] > 0))
    summary["metrics"]["delta"]["ci_excludes_zero"] = bool(
        summary["metrics"]["delta"]["ci95_low"] > 0 or summary["metrics"]["delta"]["ci95_high"] < 0)
    summary["metrics"]["delta"]["ci_above_zero"] = bool(summary["metrics"]["delta"]["ci95_low"] > 0)
    summary["metrics"]["delta"]["frac_windows_A_better_overall"] = float(np.mean(mse_A < mse_B_perm.mean(axis=1)))
    summary["timing_s"] = {
        "window_and_target": None,
        "total_elapsed": round(time.time() - t_start, 1),
    }
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k in ("counts", "metrics", "teacher_baseline", "timing_s")}, indent=2))


if __name__ == "__main__":
    main()
