"""Operator / parameter profile for CryptoJEPA-Tiny (plaintext slot simulator) and
LeWM (optional CSV merge).  Writes research/operator_profile.csv.

Usage:
    python scripts/operator_profile.py [--run runs/h_a1_wd02] [--out research/operator_profile.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.tiny import build_model  # noqa: E402
from models.export import export_model, load_export  # noqa: E402
from src.fhe import layout  # noqa: E402
from src.fhe.backends import SimBackend  # noqa: E402
from src.fhe.model_fhe import TinyFHEGraph  # noqa: E402

OPS = ["add", "add_pt", "mul_pt", "mul_ct", "square", "rotate", "rescale", "level_burn"]


def snap(stats):
    d = stats.as_dict(include_times=False)
    return {k: d[k] for k in OPS}


def diff(a, b):
    return {k: b[k] - a[k] for k in OPS}


def param_breakdown(model):
    groups = {}
    for name, p in model.named_parameters():
        if name.startswith("target_encoder"):
            continue
        if name.startswith("encoder.patch_embed"):
            g = "encoder.patch_embed"
        elif name.startswith("encoder.pos_embed") or name.startswith("encoder.cls_token"):
            g = "encoder.pos_cls"
        elif name.startswith("encoder.blocks"):
            kind = "attn" if ".attn." in name else "mlp"
            g = f"encoder.block.{kind}"
        elif name.startswith("encoder.projector"):
            g = "encoder.projector"
        elif name.startswith("action_encoder"):
            g = "action_encoder"
        elif name.startswith("predictor.blocks"):
            kind = "attn" if ".attn." in name else "mlp"
            g = f"predictor.block.{kind}"
        elif name.startswith("predictor"):
            g = "predictor.proj"
        else:
            g = "other"
        groups[g] = groups.get(g, 0) + p.numel()
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "h_a1_wd02"))
    ap.add_argument("--out", default=os.path.join(ROOT, "research", "operator_profile.csv"))
    ap.add_argument("--params-out", default=os.path.join(ROOT, "research", "params_tiny.csv"))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "tiny.yaml")))
    torch.manual_seed(3072)
    model = build_model(cfg, seed=3072).eval()
    wpath = os.path.join(args.run, "fhe_weights.npz")
    if os.path.exists(wpath):
        # load trained weights into the PyTorch model for exact operator counts
        ckpt = os.path.join(args.run, "best.pt")
        if os.path.exists(ckpt):
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
            sd = {k: v for k, v in sd.items() if not k.startswith("target_encoder")}
            model.load_state_dict(sd, strict=False)
        exp = dict(np.load(wpath))
    else:
        exp = export_model(model, cfg)

    # ---------------- parameter breakdown ----------------
    groups = param_breakdown(model)
    total = sum(groups.values())
    rows_p = [{"group": g, "params": n, "fraction": round(n / total, 4)} for g, n in sorted(groups.items())]
    rows_p.append({"group": "TOTAL (teacher excluded)", "params": total, "fraction": 1.0})
    with open(args.params_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "params", "fraction"])
        w.writeheader(); w.writerows(rows_p)
    print(f"params total={total}")
    for r in rows_p:
        print("  ", r)

    # ---------------- operator counts (simulated slot graph) ----------------
    rng = np.random.RandomState(0)
    frames = rng.uniform(-1, 1, size=(layout.H, 3, 32, 32)).astype(np.float64)
    from src.fhe.inputs import context_to_slots, actions_to_slots

    x_slots = context_to_slots(frames, normalize=False)
    B = 32
    a_single = actions_to_slots(rng.normal(0, 1, size=(layout.H, 10)), packed=False, B=1)
    a_packed = actions_to_slots(rng.normal(0, 1, size=(B, layout.H, 10)), packed=True, B=B)

    rows = []

    def run_case(name, fn, layout_name, note="slot simulator (numpy); FHE levels in docs/design.md"):
        bk = SimBackend()
        g = TinyFHEGraph(exp, bk, B_max=32)
        s0 = snap(bk.stats)
        fn(g, bk)
        s1 = snap(bk.stats)
        d = diff(s0, s1)
        rows.append({"model": "CryptoJEPA-Tiny", "case": name, "layout": layout_name,
                     **d, "level_end": 0, "note": note})

    # prepared ciphertexts for component-level measurements (sim cts are arrays)
    prep = SimBackend()
    gp = TinyFHEGraph(exp, prep, B_max=32)
    z_s = gp.encode_context(prep.encrypt(x_slots), replicate=False)
    z_p = gp.encode_context(prep.encrypt(x_slots), replicate=True)
    a_s = gp.encode_actions(prep.encrypt(a_single))
    a_p = gp.encode_actions(prep.encrypt(a_packed))

    run_case("encoder_single", lambda g, bk: g.encode_context(bk.encrypt(x_slots), replicate=False), "single")
    run_case("encoder_replicated", lambda g, bk: g.encode_context(bk.encrypt(x_slots), replicate=True), "packed")
    run_case("action_encoder", lambda g, bk: g.encode_actions(bk.encrypt(a_single)), "single")
    run_case("predictor_single", lambda g, bk: g.predict(z_s.copy(), a_s.copy(), "single"), "single")
    run_case("predictor_packed_B32", lambda g, bk: g.predict(z_p.copy(), a_p.copy(), "packed"), "packed")
    run_case("end_to_end_single", lambda g, bk: g.forward_single(bk.encrypt(x_slots), bk.encrypt(a_single)), "single")
    run_case("end_to_end_packed_B32", lambda g, bk: g.forward_packed(bk.encrypt(x_slots), bk.encrypt(a_packed)), "packed")

    # scenario estimates for B=32 (Naive / Reuse / Packed) from measured components
    get = {r["case"]: r for r in rows}
    enc = get["encoder_single"]
    act = get["action_encoder"]
    prd = get["predictor_single"]
    naive = {k: 32 * (get["end_to_end_single"][k]) for k in OPS}
    reuse = {k: enc[k] + 32 * (act[k] + prd[k]) for k in OPS}
    rows.append({"model": "CryptoJEPA-Tiny", "case": "scenario_naive_B32", "layout": "B x single",
                 **naive, "level_end": 0, "note": "32 x end_to_end_single (derived from measured components)"})
    rows.append({"model": "CryptoJEPA-Tiny", "case": "scenario_reuse_B32", "layout": "1 encoder + 32 x (action,predictor)",
                 **reuse, "level_end": 0, "note": "encoder once + 32 x (action_encoder + predictor) (derived)"})

    fields = ["model", "case", "layout"] + OPS + ["level_end", "note"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"wrote {args.out}")
    for r in rows:
        print("  ", r["case"], {k: r[k] for k in OPS})


if __name__ == "__main__":
    main()
