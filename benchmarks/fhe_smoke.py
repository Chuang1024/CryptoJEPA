"""FHE smoke test: run CryptoJEPA-Tiny end-to-end under OpenFHE CKKS and compare
with the plaintext slot simulator.

Run inside the OpenFHE conda env on the compute host:

    python benchmarks/fhe_smoke.py --weights runs/tiny/fhe_weights.npz \
        --keydir fhe_keys/tiny --out results/raw/fhe_smoke.json [--mode packed --B 8]

The first run generates the client key material (context, pk, sk, eval keys) in
``--keydir``; later runs reuse it (the secret key is only loaded by the client
part / simulator comparison).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.fhe import context as fhe_ctx  # noqa: E402
from src.fhe import layout  # noqa: E402
from src.fhe.backends import FHEBackend, SimBackend  # noqa: E402
from src.fhe.inputs import actions_to_slots, context_to_slots  # noqa: E402
from src.fhe.model_fhe import TinyFHEGraph, extract_predictions  # noqa: E402


def make_inputs(B: int, packed: bool, seed: int = 0):
    rng = np.random.RandomState(seed)
    H = layout.H
    frames = rng.uniform(-1, 1, size=(H, 3, 32, 32)).astype(np.float64)
    if packed:
        actions = rng.normal(0, 1, size=(B, H, 10)).astype(np.float64)
    else:
        actions = rng.normal(0, 1, size=(H, 10)).astype(np.float64)
    x_slots = context_to_slots(frames, normalize=False)
    a_slots = actions_to_slots(actions, packed=packed, B=B)
    return frames, actions, x_slots, a_slots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--keydir", default="fhe_keys/tiny")
    ap.add_argument("--out", default="results/raw/fhe_smoke.json")
    ap.add_argument("--mode", choices=["single", "packed"], default="single")
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--reuse-keys", action="store_true")
    ap.add_argument("--skip-sim", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    exp = dict(np.load(args.weights))
    packed = args.mode == "packed"
    B = args.B if packed else 1
    frames, actions, x_slots, a_slots = make_inputs(B, packed)

    result = {"mode": args.mode, "B": B, "weights": args.weights}

    # ---------------- plaintext slot simulator reference ----------------
    if not args.skip_sim:
        t0 = time.perf_counter()
        sim = SimBackend()
        gsim = TinyFHEGraph(exp, sim, verbose=True)
        ysim = gsim.forward_packed(sim.encrypt(x_slots), sim.encrypt(a_slots)) if packed else \
            gsim.forward_single(sim.encrypt(x_slots), sim.encrypt(a_slots))
        ref = extract_predictions(sim.decrypt(ysim), packed=packed, B=B)
        result["sim"] = {
            "build_s": time.perf_counter() - t0,
            "pred_shape": list(ref.shape),
            "ops": sim.stats.as_dict(include_times=False),
        }
        print(f"[sim] pred shape {ref.shape}, ops {result['sim']['ops']}")
    else:
        ref = None

    # ---------------- FHE: client setup ----------------
    from openfhe import BINARY, DeserializeCiphertextString, Serialize

    t_all = time.perf_counter()
    kp = fhe_ctx.KeyPaths(args.keydir)
    have_keys = args.reuse_keys and os.path.exists(kp.path(kp.context)) and os.path.exists(kp.path(kp.eval_rot_key))
    setup = {}
    if not have_keys:
        cc = fhe_ctx.build_context()
        keys, timings = fhe_ctx.generate_keys(cc)
        sizes = fhe_ctx.save_client_material(cc, keys, args.keydir)
        setup.update(timings)
        setup["key_bytes"] = sizes
    else:
        cc = fhe_ctx.load_context(args.keydir)
        keys = None
        setup["reused_keys"] = True
        meta = json.load(open(kp.path(kp.meta)))
        setup["key_bytes"] = meta["sizes"]
    result["client_setup"] = setup
    print(f"[client setup] {setup}")

    # ---------------- FHE: server setup ----------------
    t0 = time.perf_counter()
    if have_keys:
        load_t = fhe_ctx.load_eval_keys(args.keydir, verbose=False)
    else:
        load_t = {"note": "keys generated in this process; already in cache"}
    pub = fhe_ctx.load_public_key(args.keydir)
    fhe_bk = FHEBackend(cc, public_key=pub, secret_key=None)
    graph = TinyFHEGraph(exp, fhe_bk, verbose=True)
    result["server_setup"] = {
        "load_eval_keys_s": load_t,
        "graph_build_s": time.perf_counter() - t0,
        "eval_key_bytes": setup.get("key_bytes", {}).get("eval_key_bytes"),
    }
    print(f"[server setup] {result['server_setup']}")

    # ---------------- client encrypt ----------------
    from openfhe import DeserializePrivateKeyString, DeserializePublicKeyString

    def _read(path):
        with open(path, "rb") as f:
            return f.read()

    sk = DeserializePrivateKeyString(_read(kp.path(kp.secret_key)), BINARY)
    pub = DeserializePublicKeyString(_read(kp.path(kp.public_key)), BINARY)
    enc_bk = FHEBackend(cc, public_key=pub, secret_key=sk)
    t0 = time.perf_counter()
    x_ct = enc_bk.encrypt(x_slots)
    t_enc_x = time.perf_counter() - t0
    t0 = time.perf_counter()
    a_ct = enc_bk.encrypt(a_slots)
    t_enc_a = time.perf_counter() - t0
    x_blob = Serialize(x_ct, BINARY)
    a_blob = Serialize(a_ct, BINARY)
    result["encryption"] = {
        "encrypt_x_s": t_enc_x, "encrypt_a_s": t_enc_a,
        "upload_x_bytes": len(x_blob), "upload_a_bytes": len(a_blob),
        "upload_total_bytes": len(x_blob) + len(a_blob),
    }
    print(f"[client] encrypt x={t_enc_x:.2f}s a={t_enc_a:.2f}s upload={len(x_blob)+len(a_blob)} bytes")

    # ---------------- server: deserialize and evaluate ----------------
    t0 = time.perf_counter()
    x_ct_s = DeserializeCiphertextString(x_blob, BINARY)
    a_ct_s = DeserializeCiphertextString(a_blob, BINARY)
    t_deser = time.perf_counter() - t0
    stage = {}
    t0 = time.perf_counter()
    z = graph.encode_context(x_ct_s, replicate=packed)
    stage["encoder_s"] = time.perf_counter() - t0
    stage["encoder_level"] = fhe_bk.level(z)
    t0 = time.perf_counter()
    a_emb = graph.encode_actions(a_ct_s)
    stage["action_encoder_s"] = time.perf_counter() - t0
    stage["action_level"] = fhe_bk.level(a_emb)
    t0 = time.perf_counter()
    y_ct = graph.predict(z, a_emb, "packed" if packed else "single")
    stage["predictor_s"] = time.perf_counter() - t0
    stage["predictor_level"] = fhe_bk.level(y_ct)
    stage["deserialize_inputs_s"] = t_deser
    stage["eval_total_s"] = stage["encoder_s"] + stage["action_encoder_s"] + stage["predictor_s"]
    result["evaluation"] = stage
    result["fhe_ops"] = fhe_bk.stats.as_dict(include_times=True)
    print(f"[server] encoder={stage['encoder_s']:.2f}s action={stage['action_encoder_s']:.2f}s "
          f"predictor={stage['predictor_s']:.2f}s total={stage['eval_total_s']:.2f}s levels="
          f"{stage['encoder_level']}/{stage['action_level']}/{stage['predictor_level']}")

    # ---------------- download + decrypt ----------------
    t0 = time.perf_counter()
    y_blob = Serialize(y_ct, BINARY)
    t_ser = time.perf_counter() - t0
    y_ct_c = DeserializeCiphertextString(y_blob, BINARY)
    t0 = time.perf_counter()
    vec = enc_bk.decrypt(y_ct_c)
    t_dec = time.perf_counter() - t0
    pred = extract_predictions(vec, packed=packed, B=B)
    result["communication"] = {
        "download_bytes": len(y_blob), "serialize_output_s": t_ser, "decrypt_s": t_dec,
    }
    print(f"[client] download={len(y_blob)} bytes decrypt={t_dec:.2f}s")

    if ref is not None:
        err = pred - ref
        mse = float(np.mean(err ** 2))
        rel = float(np.linalg.norm(err) / (np.linalg.norm(ref) + 1e-12))
        cos = float(np.mean(np.sum(pred * ref, -1) /
                            (np.linalg.norm(pred, axis=-1) * np.linalg.norm(ref, axis=-1) + 1e-12)))
        mx = float(np.max(np.abs(err)))
        result["accuracy_vs_sim"] = {"mse": mse, "rel_l2": rel, "cosine": cos, "max_abs": mx,
                                     "ref_norm": float(np.linalg.norm(ref))}
        print(f"[accuracy vs sim] mse={mse:.3e} rel_l2={rel:.3e} cos={cos:.6f} max_abs={mx:.3e}")

    result["wall_s"] = time.perf_counter() - t_all
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[done] wrote {args.out} (wall {result['wall_s']:.1f}s)")


if __name__ == "__main__":
    main()
