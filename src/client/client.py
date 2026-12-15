"""CryptoJEPA client (holds the secret key, encrypts inputs, decrypts results).

Modes
-----
keygen : generate CKKS key material into ``--keydir`` and export the public
         server bundle (context, public key, eval keys) to ``--server-keys``.
run    : encrypt inputs for each job, send serialized ciphertexts to the server over
         TCP, receive the serialized output ciphertext(s), decrypt and score them
         against the plaintext reference.

Run (compute host, OpenFHE conda env):
    python src/client/client.py keygen --keydir /root/fhe_keys/tiny_fixed \
        --server-keys /root/fhe_keys/tiny_fixed_server
    python src/client/client.py run --keydir /root/fhe_keys/tiny_fixed \
        --data-eval data/fhe_eval_samples.npz --data-ablation data/fhe_ablation.npz \
        --jobs jobs.json --port 9600 --out results/raw/client.jsonl --shard 0 --nshards 1
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.fhe import context as fhe_ctx  # noqa: E402
from src.fhe import layout  # noqa: E402
from src.fhe.backends import FHEBackend  # noqa: E402
from src.fhe.inputs import actions_to_slots, context_to_slots  # noqa: E402
from src.fhe.model_fhe import extract_predictions  # noqa: E402
from src.fhe.protocol import recv_message, send_message  # noqa: E402


def do_keygen(args):
    t0 = time.perf_counter()
    cc = fhe_ctx.build_context()
    keys, timings = fhe_ctx.generate_keys(cc)
    sizes = fhe_ctx.save_client_material(cc, keys, args.keydir)
    bundle = fhe_ctx.export_server_bundle(args.keydir, args.server_keys)
    info = {"keygen": timings, "sizes": sizes, "server_bundle": bundle,
            "total_s": time.perf_counter() - t0}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(info, f)
    print(json.dumps(info, indent=2))


def lat_metrics(pred, ref):
    pred = np.asarray(pred, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    err = pred - ref
    n = np.linalg.norm(ref, axis=-1)
    pn = np.linalg.norm(pred, axis=-1)
    return {
        "mse": float(np.mean(err ** 2)),
        "rel_l2": float(np.mean(np.linalg.norm(err, axis=-1) / (n + 1e-12))),
        "cosine": float(np.mean(np.sum(pred * ref, -1) / (pn * n + 1e-12))),
        "max_abs": float(np.max(np.abs(err))),
        "ref_norm": float(np.mean(n)),
    }


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    k = sub.add_parser("keygen")
    k.add_argument("--keydir", required=True)
    k.add_argument("--server-keys", required=True)
    k.add_argument("--out", default="results/raw/keygen.json")
    k.add_argument("--out-dir")
    r = sub.add_parser("run")
    r.add_argument("--keydir", required=True)
    r.add_argument("--data-eval", required=True)
    r.add_argument("--data-ablation", required=True)
    r.add_argument("--jobs", required=True)
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=9600)
    r.add_argument("--out", default="results/raw/client.jsonl")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    r.add_argument("--timeout", type=float, default=3600.0)
    args = ap.parse_args()
    if args.mode == "keygen":
        do_keygen(args)
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0 = time.perf_counter()
    cc = fhe_ctx.load_context(args.keydir)
    sk = fhe_ctx.load_secret_key(args.keydir)
    pk = fhe_ctx.load_public_key(args.keydir)
    bk = FHEBackend(cc, public_key=pk, secret_key=sk)
    client_setup_s = time.perf_counter() - t0

    ev = np.load(args.data_eval)
    ab = np.load(args.data_ablation)
    jobs = json.load(open(args.jobs))
    my_jobs = [(i, j) for i, j in enumerate(jobs) if i % args.nshards == args.shard]
    logf = open(args.out, "a")
    logf.write(json.dumps({"event": "client_setup", "client_setup_s": client_setup_s,
                           "n_jobs": len(my_jobs), "shard": args.shard,
                           "nshards": args.nshards, "port": args.port}) + "\n")
    logf.flush()
    print(f"[client] ready: {len(my_jobs)} jobs, port {args.port}", flush=True)

    for local_i, (gi, job) in enumerate(my_jobs):
        ds = job.get("dataset", "eval")
        recipe = job["recipe"]
        B = int(job.get("B", 1))
        sample = int(job.get("sample", 0))
        # ---------------- build client inputs ----------------
        t_job = time.perf_counter()
        if ds == "eval":
            frames = ev["frames"][sample]          # (H,3,32,32) normalised
            actions = ev["actions"][sample]        # (H,10) normalised
            ref = ev["ref_pred"][sample]           # (64,)
            if recipe not in ("single",):
                raise ValueError("eval dataset supports only the 'single' recipe")
            x_slots = context_to_slots(frames, normalize=False)
            a_slots_list = [actions_to_slots(actions, packed=False, B=1)]
        else:
            frames = ab["frames"]                  # (H,3,32,32)
            actions = ab["actions"][:B]            # (B,H,10)
            ref = ab["ref_pred"][:B]               # (B,64)
            x_slots = context_to_slots(frames, normalize=False)
            if recipe == "packed":
                a_slots_list = [actions_to_slots(actions, packed=True, B=B)]
            else:
                a_slots_list = [actions_to_slots(actions[b], packed=False, B=1) for b in range(B)]
        t_enc = time.perf_counter()
        x_blob = bk.serialize_ct(bk.encrypt(x_slots))
        t_enc_x = time.perf_counter() - t_enc
        t_enc = time.perf_counter()
        a_blobs = [bk.serialize_ct(bk.encrypt(a)) for a in a_slots_list]
        t_enc_a = time.perf_counter() - t_enc
        upload = len(x_blob) + sum(len(b) for b in a_blobs)
        # ---------------- send / receive ----------------
        t_net = time.perf_counter()
        with socket.create_connection((args.host, args.port), timeout=60) as sock:
            sock.settimeout(args.timeout)
            hdr = {"recipe": recipe, "B": B, "sample": sample, "dataset": ds,
                   "blobs": [{"name": "x", "nbytes": len(x_blob)}] +
                            [{"name": f"a{i}", "nbytes": len(b)} for i, b in enumerate(a_blobs)]}
            send_message(sock, hdr, [x_blob] + a_blobs)
            t_send = time.perf_counter()
            resp, y_blobs = recv_message(sock)
            t_recv = time.perf_counter()
        roundtrip_s = t_recv - t_net
        # ---------------- decrypt + score ----------------
        t_dec = time.perf_counter()
        preds = []
        for blob in y_blobs:
            vec = bk.decrypt(bk.deserialize_ct(blob))
            if recipe == "packed":
                preds.append(extract_predictions(vec, packed=True, B=B))
            else:
                preds.append(extract_predictions(vec, packed=False, B=1))
        if recipe in ("naive", "reuse"):
            pred = np.concatenate(preds, axis=0)
        else:
            pred = preds[0]
        t_dec = time.perf_counter() - t_dec
        m = lat_metrics(pred, ref)
        e2e_s = time.perf_counter() - t_job
        rec = {
            "event": "job", "global_idx": gi, "dataset": ds, "recipe": recipe, "B": B,
            "sample": sample,
            "client": {
                "encrypt_x_s": t_enc_x, "encrypt_a_s": t_enc_a, "upload_bytes": upload,
                "send_s": t_send - t_net, "server_wait_s": t_recv - t_send,
                "download_bytes": sum(len(b) for b in y_blobs), "decrypt_s": t_dec,
                "e2e_s": e2e_s,
                "encrypt_s": t_enc_x + t_enc_a,
            },
            "server": {"timings": resp.get("timings"), "levels": resp.get("levels"),
                       "ops": resp.get("ops"), "n_outputs": resp.get("n_outputs")},
            "accuracy_vs_plaintext": m,
        }
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(f"[client] job {gi} ({recipe} B={B} ds={ds} s={sample}): "
              f"e2e={e2e_s:.1f}s enc={t_enc_x+t_enc_a:.2f}s dec={t_dec:.2f}s "
              f"rel_l2={m['rel_l2']:.2e} cos={m['cosine']:.6f} "
              f"server_eval={resp.get('timings', {}).get('eval_total_s', -1):.1f}s", flush=True)
    logf.close()


if __name__ == "__main__":
    main()
