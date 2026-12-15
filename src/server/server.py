"""CryptoJEPA evaluation server (semi-honest, ciphertext-only).

The server receives only the public material directory (``--server-keys``: CKKS
context, public key and evaluation keys; **no secret key**), the public model
weights, and serialized ciphertexts over a TCP socket.  It evaluates the full
encoder / action encoder / predictor recipe and returns serialized ciphertext(s).
It never decrypts.

Run (compute host, OpenFHE conda env):
    python src/server/server.py --server-keys /root/fhe_keys/tiny_fixed_server \
        --weights runs/tiny/fhe_weights.npz --port 9600 --out results/raw/server.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from src.fhe import context as fhe_ctx  # noqa: E402
from src.fhe import layout  # noqa: E402
from src.fhe.backends import FHEBackend  # noqa: E402
from src.fhe.model_fhe import TinyFHEGraph  # noqa: E402
from src.fhe.protocol import recv_message, send_message  # noqa: E402


def peak_rss_mb():
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss) / 1e6
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-keys", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9600)
    ap.add_argument("--out", default="results/raw/server.jsonl")
    ap.add_argument("--max-requests", type=int, default=0, help="0 = unlimited")
    ap.add_argument("--graph-b", type=int, default=layout.B_MAX)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    t0 = time.perf_counter()
    cc = fhe_ctx.load_context(args.server_keys)
    load_t = fhe_ctx.load_eval_keys(args.server_keys, verbose=False)
    exp = dict(np.load(args.weights))
    bk = FHEBackend(cc, public_key=None, secret_key=None)
    graph = TinyFHEGraph(exp, bk, B_max=args.graph_b, verbose=True)
    setup = {
        "load_context_s": load_t.get("eval_mult_load_s", 0) + load_t.get("eval_rot_load_s", 0),
        "graph_build_s": time.perf_counter() - t0,
        "peer": "pk/sk NOT loaded (server has no secret key)",
    }
    logf = open(args.out, "a")
    logf.write(json.dumps({"event": "server_setup", "setup": setup, "port": args.port}) + "\n")
    logf.flush()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(4)
    print(f"SERVER_READY port={args.port} setup={json.dumps(setup)}", flush=True)
    stop = {"flag": False}

    def _sig(*_):
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    srv.settimeout(1.0)
    n_req = 0
    try:
        while not stop["flag"]:
            if args.max_requests and n_req >= args.max_requests:
                break
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                continue
            with conn:
                conn.settimeout(600)
                h, blobs = recv_message(conn)
                recipe = h["recipe"]
                B = int(h.get("B", 1))
                sample = h.get("sample", -1)
                t_req = time.perf_counter()
                t_dec0 = time.perf_counter()
                x_blob = blobs[0]
                a_blobs = blobs[1:]
                x_ct = bk.deserialize_ct(x_blob)
                a_cts = [bk.deserialize_ct(b) for b in a_blobs]
                t_deser = time.perf_counter() - t_dec0
                stats0 = json.loads(json.dumps(bk.stats.as_dict(include_times=False)))
                t_enc = t_act = t_pred = 0.0
                y_cts = []
                lv = {}
                if recipe == "single":
                    t = time.perf_counter()
                    z = graph.encode_context(x_ct, replicate=False)
                    t_enc = time.perf_counter() - t
                    t = time.perf_counter()
                    a_emb = graph.encode_actions(a_cts[0])
                    t_act = time.perf_counter() - t
                    t = time.perf_counter()
                    y = graph.predict(z, a_emb, "single")
                    t_pred = time.perf_counter() - t
                    y_cts = [y]
                    lv = {"encoder": bk.level(z), "action": bk.level(a_emb), "predictor": bk.level(y)}
                elif recipe == "packed":
                    t = time.perf_counter()
                    z = graph.encode_context(x_ct, replicate=True)
                    t_enc = time.perf_counter() - t
                    t = time.perf_counter()
                    a_emb = graph.encode_actions(a_cts[0])
                    t_act = time.perf_counter() - t
                    t = time.perf_counter()
                    y = graph.predict(z, a_emb, "packed")
                    t_pred = time.perf_counter() - t
                    y_cts = [y]
                    lv = {"encoder": bk.level(z), "action": bk.level(a_emb), "predictor": bk.level(y)}
                elif recipe == "reuse":
                    t = time.perf_counter()
                    z = graph.encode_context(x_ct, replicate=False)
                    t_enc = time.perf_counter() - t
                    for b in range(B):
                        t = time.perf_counter()
                        a_emb = graph.encode_actions(a_cts[b])
                        t_act += time.perf_counter() - t
                        t = time.perf_counter()
                        y = graph.predict(z, a_emb, "single")
                        t_pred += time.perf_counter() - t
                        y_cts.append(y)
                    lv = {"encoder": bk.level(z), "action": bk.level(a_emb), "predictor": bk.level(y)}
                elif recipe == "naive":
                    for b in range(B):
                        t = time.perf_counter()
                        z = graph.encode_context(x_ct, replicate=False)
                        t_enc += time.perf_counter() - t
                        t = time.perf_counter()
                        a_emb = graph.encode_actions(a_cts[b])
                        t_act += time.perf_counter() - t
                        t = time.perf_counter()
                        y = graph.predict(z, a_emb, "single")
                        t_pred += time.perf_counter() - t
                        y_cts.append(y)
                    lv = {"encoder": bk.level(z), "action": bk.level(a_emb), "predictor": bk.level(y)}
                else:
                    raise ValueError(f"unknown recipe {recipe}")
                # output serialization + byte counts
                t = time.perf_counter()
                y_blobs = [bk.serialize_ct(y) for y in y_cts]
                t_ser = time.perf_counter() - t
                stats1 = bk.stats.as_dict(include_times=False)
                ops = {k: int(stats1[k] - stats0[k]) for k in stats0 if k in stats1 and isinstance(stats1[k], (int, float))}
                resp = {
                    "ok": True, "recipe": recipe, "B": B, "sample": sample,
                    "timings": {
                        "deserialize_s": t_deser, "encoder_s": t_enc, "action_s": t_act,
                        "predictor_s": t_pred, "serialize_s": t_ser,
                        "eval_total_s": t_enc + t_act + t_pred,
                        "server_total_s": time.perf_counter() - t_req,
                    },
                    "levels": lv, "ops": ops,
                    "n_outputs": len(y_blobs),
                    "output_bytes": sum(len(b) for b in y_blobs),
                    "blobs": [{"name": f"y{i}", "nbytes": len(b)} for i, b in enumerate(y_blobs)],
                }
                send_message(conn, resp, y_blobs)
                rec = {"event": "request", "recipe": recipe, "B": B, "sample": sample,
                       "timings": resp["timings"], "levels": lv, "ops": ops,
                       "upload_bytes": len(x_blob) + sum(len(b) for b in a_blobs),
                       "download_bytes": resp["output_bytes"],
                       "peak_rss_mb": peak_rss_mb()}
                logf.write(json.dumps(rec) + "\n"); logf.flush()
                n_req += 1
                print(f"[server] req#{n_req} recipe={recipe} B={B} sample={sample} "
                      f"enc={t_enc:.1f}s act={t_act:.1f}s pred={t_pred:.1f}s", flush=True)
    finally:
        srv.close()
        logf.close()
        print("[server] exit", flush=True)


if __name__ == "__main__":
    main()
