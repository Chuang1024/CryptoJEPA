"""Validate the slot-level simulated FHE graph against the PyTorch Tiny model.

Run from the repository root:  python tests/unit/test_sim_graph.py
(The FHE backend is validated separately on the compute host.)
"""
import os
import sys

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "models"))

from models.tiny import build_model  # noqa: E402
from models.export import export_model  # noqa: E402
from src.fhe import layout  # noqa: E402
from src.fhe.backends import SimBackend  # noqa: E402
from src.fhe.model_fhe import TinyFHEGraph, extract_predictions  # noqa: E402


def main():
    with open(os.path.join(ROOT, "configs", "tiny.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    torch.manual_seed(0)
    model = build_model(cfg, seed=0).eval()
    exp = export_model(model, cfg)
    bk = SimBackend()
    graph = TinyFHEGraph(exp, bk)

    B = 5
    rng = np.random.RandomState(0)
    frames = rng.uniform(-1, 1, size=(B, 3, 3, 32, 32)).astype(np.float32)  # 2 context + next
    actions = rng.normal(0, 1, size=(B, 2, 10)).astype(np.float32)

    # ---- PyTorch reference ----
    with torch.no_grad():
        z_ctx = model.encode(torch.from_numpy(frames[:, :2]))          # (B,2,64)
        pred_pt = model.predict(z_ctx, torch.from_numpy(actions))      # (B,2,64)
        z0 = z_ctx[:, 0].numpy()
        z1 = z_ctx[:, 1].numpy()

    # ---- simulated FHE graph: single candidate (sample 0) ----
    patches_all = model.build_patches(torch.from_numpy(frames), cfg["data"]["patch_size"]).numpy()
    x_slots = layout.zeros()
    for f in range(2):
        for p, blk in enumerate(layout.ENC_PATCH_BLOCKS[f]):
            layout.put_block(x_slots, blk, patches_all[0, f, p], 0)
    a_slots = layout.encode_actions_slots(actions[0], [0, 1])
    x_ct = bk.encrypt(x_slots)
    a_ct = bk.encrypt(a_slots)
    y_ct = graph.forward_single(x_ct, a_ct)
    pred_sim = extract_predictions(bk.decrypt(y_ct), packed=False, B=1)[0]
    ref = pred_pt[0, -1].numpy()
    err = np.abs(pred_sim - ref)
    print("single: max abs err =", err.max(), "rel L2 =", np.linalg.norm(pred_sim - ref) / (np.linalg.norm(ref) + 1e-12))

    # check context latents + replication
    z_rep = graph.encode_context(x_ct, replicate=True)
    zvec = bk.decrypt(z_rep)
    z0_sim = zvec[0 * layout.L: 0 * layout.L + 64]
    z1_sim = zvec[1 * layout.L: 1 * layout.L + 64]
    print("z0 err:", np.abs(z0_sim - z0[0]).max(), " z1 err:", np.abs(z1_sim - z1[0]).max())
    zall = layout.extract_tokens_slots(zvec, [3 * b + t for b in range(5) for t in range(2)], width=128)
    print("replication err:", np.abs(zall[0::2, :64] - z0[0]).max(), np.abs(zall[1::2, :64] - z1[0]).max(),
          "dup check:", np.abs(zall[:, :64] - zall[:, 64:]).max())

    # ---- simulated FHE graph: packed candidates ----
    all_actions = rng.normal(0, 1, size=(B, 2, 10)).astype(np.float32)
    all_actions[0] = actions[0]
    a_slots2 = layout.zeros()
    for b in range(B):
        for t in range(2):
            layout.put_block(a_slots2, 3 * b + t, all_actions[b, t], 0)
    y2 = graph.forward_packed(x_ct, bk.encrypt(a_slots2))
    p2 = extract_predictions(bk.decrypt(y2), packed=True, B=B)
    with torch.no_grad():
        # packed graph reuses sample 0's context latents for every candidate
        z_rep_pt = z_ctx[:1].expand(B, -1, -1).contiguous()
        pred_pt2 = model.predict(z_rep_pt, torch.from_numpy(all_actions))
    ref2 = pred_pt2[:, -1].numpy()
    print("packed: max abs err =", np.abs(p2 - ref2).max(), "rel L2 =",
          np.linalg.norm(p2 - ref2) / (np.linalg.norm(ref2) + 1e-12))
    print("op counts:", bk.stats.as_dict(include_times=False))
    print("rotation keys needed:", len(layout.all_rotation_indices()))

    assert np.abs(pred_sim - ref).max() < 1e-3, "single graph mismatch"
    assert np.abs(p2 - ref2).max() < 1e-3, "packed graph mismatch"
    print("OK")


if __name__ == "__main__":
    main()
