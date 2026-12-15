"""Generate results tables (CSV + Markdown) from raw logs.

Reads:
    results/raw/exp1/summary.json          (correctness, 12 samples)
    results/raw/exp3/summary.json          (Naive/Reuse/Packed ablation; measured subset)
    results/raw/fhe_smoke_clean_omp16.json (clean single-candidate reference)
    results/raw/fhe_smoke_clean.json       (default-threading reference)
    results/raw/keygen.json                (key generation / serialization timing)
    results/raw/lewm_repro.json            (official LeWM plaintext reproduction)
    runs/tiny/metrics.json                 (CryptoJEPA-Tiny validation)
Writes results/tables/*.csv and *.md.
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
TAB = os.path.join(ROOT, "results", "tables")
os.makedirs(TAB, exist_ok=True)


def load(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(v, nd=3):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.3e}"
        return f"{v:.{nd}f}"
    return str(v)


def write_md(path, headers, rows, title=None, note=None):
    with open(path, "w", encoding="utf-8") as f:
        if title:
            f.write(f"# {title}\n\n")
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join(["---"] * len(headers)) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(c) for c in r) + " |\n")
        if note:
            f.write("\n" + note + "\n")


# --------------------------------------------------------------------------- #
def exp1_table():
    d = load(os.path.join(RAW, "exp1", "summary.json"))
    if not d:
        print("exp1 summary missing; skip")
        return
    rows = []
    jobs = sorted(d["jobs"], key=lambda r: r["sample"])
    for r in jobs:
        sv = r["server"]["timings"] or {}
        cl = r["client"]
        ac = r["accuracy_vs_plaintext"]
        rows.append([
            r["sample"], round(sv.get("encoder_s", 0), 2), round(sv.get("action_s", 0), 2),
            round(sv.get("predictor_s", 0), 2), round(sv.get("eval_total_s", 0), 2),
            round(cl["e2e_s"], 2), round(cl["encrypt_s"], 3), round(cl["decrypt_s"], 3),
            cl["upload_bytes"], cl["download_bytes"],
            ac["mse"], ac["rel_l2"], ac["cosine"], ac["max_abs"],
        ])
    headers = ["sample", "encoder_s", "action_s", "predictor_s", "eval_total_s", "e2e_s",
               "encrypt_s", "decrypt_s", "upload_bytes", "download_bytes",
               "mse", "rel_l2", "cosine", "max_abs"]
    with open(os.path.join(TAB, "exp1_correctness.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(headers); w.writerows(rows)
    agg = {
        "n": len(rows),
        "eval_mean": mean([r[4] for r in rows]), "eval_min": min(r[4] for r in rows),
        "eval_max": max(r[4] for r in rows), "e2e_mean": mean([r[5] for r in rows]),
        "enc_mean": mean([r[1] for r in rows]), "act_mean": mean([r[2] for r in rows]),
        "pred_mean": mean([r[3] for r in rows]),
        "mse_mean": mean([r[10] for r in rows]), "rel_mean": mean([r[11] for r in rows]),
        "cos_mean": mean([r[12] for r in rows]), "cos_min": min(r[12] for r in rows),
        "maxabs_max": max(r[13] for r in rows),
        "upload_bytes": rows[0][8], "download_bytes": rows[0][9],
    }
    with open(os.path.join(TAB, "exp1_summary.json"), "w") as f:
        json.dump(agg, f, indent=2)
    write_md(
        os.path.join(TAB, "exp1_correctness.md"), headers, rows,
        "Experiment 1 — FHE correctness on 12 held-out real samples (client/server split)",
        f"Summary: n={agg['n']}; eval total mean {agg['eval_mean']:.2f} s "
        f"(min {agg['eval_min']:.2f}, max {agg['eval_max']:.2f}); e2e mean {agg['e2e_mean']:.2f} s; "
        f"encoder/action/predictor mean {agg['enc_mean']:.2f}/{agg['act_mean']:.2f}/{agg['pred_mean']:.2f} s; "
        f"FHE-vs-plaintext MSE mean {agg['mse_mean']:.3e}, rel L2 mean {agg['rel_mean']:.3e}, "
        f"cos mean {agg['cos_mean']:.6f} (min {agg['cos_min']:.6f}), max abs max {agg['maxabs_max']:.3e}. "
        f"Upload {agg['upload_bytes']} B, download {agg['download_bytes']} B. "
        "Raw: results/raw/exp1/.",
    )
    print("wrote exp1 tables:", len(rows), "samples")


# --------------------------------------------------------------------------- #
def exp2_table():
    runs = {
        "default threading": load(os.path.join(RAW, "fhe_smoke_clean.json")),
        "OMP_NUM_THREADS=8": load(os.path.join(RAW, "fhe_smoke_clean_omp8.json")),
        "OMP_NUM_THREADS=16": load(os.path.join(RAW, "fhe_smoke_clean_omp16.json")),
    }
    kg = load(os.path.join(RAW, "keygen.json"))
    rows = []
    for name, d in runs.items():
        if not d:
            continue
        e = d["evaluation"]
        acc = d.get("accuracy_vs_sim", {})
        enc = d["encryption"]
        com = d["communication"]
        rows.append([
            name,
            round(d["client_setup"].get("key_bytes", {}).get("eval_key_bytes", 0) / 1e9, 3),
            round(d["server_setup"]["load_eval_keys_s"]["eval_mult_load_s"] + d["server_setup"]["load_eval_keys_s"]["eval_rot_load_s"], 2),
            round(d["server_setup"]["graph_build_s"], 2),
            round(enc["encrypt_x_s"], 3), round(enc["encrypt_a_s"], 3),
            round(e["encoder_s"], 2), round(e["action_encoder_s"], 2), round(e["predictor_s"], 2),
            round(e["eval_total_s"], 2), round(d["wall_s"], 2),
            e["encoder_level"], e["action_level"], e["predictor_level"],
            acc.get("max_abs"), acc.get("rel_l2"), acc.get("cosine"),
            enc["upload_total_bytes"], com["download_bytes"], round(com["decrypt_s"], 3),
        ])
    headers = ["threads", "eval_keys_GB", "eval_key_load_s", "graph_build_s", "encrypt_x_s",
               "encrypt_a_s", "encoder_s", "action_s", "predictor_s", "eval_total_s", "wall_s",
               "enc_level", "act_level", "pred_level", "max_abs", "rel_l2", "cosine",
               "upload_bytes", "download_bytes", "decrypt_s"]
    with open(os.path.join(TAB, "exp2_performance.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(headers); w.writerows(rows)
    kg_rows = []
    if kg:
        k = kg["keygen"]
        sz = kg["sizes"]
        gen = k["keygen_s"] + k["eval_mult_keygen_s"] + k["eval_rot_keygen_s"]
        kg_rows = [
            ["key pair generation", None, None, f"{k['keygen_s']:.2f} s"],
            ["eval mult key generation", None, None, f"{k['eval_mult_keygen_s']:.2f} s"],
            ["eval rotation key generation (51 keys)", None, None, f"{k['eval_rot_keygen_s']:.2f} s"],
            ["key generation total (client)", None, None, f"{gen:.2f} s"],
            ["key serialisation (client)", None, None, f"{sz['serialization_s']:.2f} s"],
            ["server bundle export + total wall", None, None, f"{kg['total_s']:.2f} s (incl. generation, serialisation, bundle copy)"],
            ["secret key", sz["secret_key_bytes"], round(sz["secret_key_bytes"] / 1e6, 2), "MB; client only, never uploaded"],
            ["public key", sz["public_key_bytes"], round(sz["public_key_bytes"] / 1e6, 2), "MB; server bundle"],
            ["eval mult key", sz["eval_mult_key_bytes"], round(sz["eval_mult_key_bytes"] / 1e6, 2), "MB; server bundle"],
            ["eval rotation key", sz["eval_rot_key_bytes"], round(sz["eval_rot_key_bytes"] / 1e6, 2), "MB; 51 rotation indices"],
            ["eval keys total", sz["eval_key_bytes"], round(sz["eval_key_bytes"] / 1e9, 3), "GB; server bundle"],
            ["context", sz["context_bytes"], round(sz["context_bytes"] / 1e3, 2), "KB"],
        ]
    with open(os.path.join(TAB, "exp2_keygen.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["item", "bytes", "MB_or_GB", "note"]); w.writerows(kg_rows)
    write_md(
        os.path.join(TAB, "exp2_performance.md"), headers, rows,
        "Experiment 2 — End-to-end system performance (single candidate, trained weights)",
        "Clean single-candidate runs on the 16-vCPU cgroup host (separate client/server "
        "processes, serialized ciphertexts). Columns: eval-key size, key load, graph build, "
        "client encryption, server stage times, total eval, wall, measured CKKS levels, "
        "FHE-vs-sim error, upload/download bytes and decrypt time. Default threading "
        "oversubscribes the 16-vCPU quota; OMP_NUM_THREADS=8/16 is the tuned configuration. "
        "Key material sizes/timing in exp2_keygen.md; raw logs: results/raw/fhe_smoke_clean*.json, keygen.json.",
    )
    write_md(
        os.path.join(TAB, "exp2_keygen.md"), ["item", "bytes", "MB_or_GB", "note"], kg_rows,
        "Experiment 2 — Key generation and material sizes (CKKS, depth 28, 51 rotations)",
    )
    print("wrote exp2 tables")


# --------------------------------------------------------------------------- #
def exp3_tables():
    d = load(os.path.join(RAW, "exp3", "summary.json"))
    close = load(os.path.join(RAW, "fhe_smoke_clean_omp16.json"))
    if not d:
        print("exp3 summary missing; skip")
        return
    measured = {}
    for r in d["jobs"]:
        sv = r["server"]["timings"] or {}
        measured[(r["recipe"], r["B"])] = {
            "encoder_s": sv.get("encoder_s"), "action_s": sv.get("action_s"),
            "predictor_s": sv.get("predictor_s"), "eval_s": sv.get("eval_total_s"),
            "e2e_s": r["client"]["e2e_s"], "upload": r["client"]["upload_bytes"],
            "download": r["client"]["download_bytes"], "n_out": r["server"]["n_outputs"],
            "rel_l2": r["accuracy_vs_plaintext"]["rel_l2"],
            "cos": r["accuracy_vs_plaintext"]["cosine"],
            "mse": r["accuracy_vs_plaintext"]["mse"],
            "max_abs": r["accuracy_vs_plaintext"]["max_abs"],
            "ops": r["server"]["ops"],
        }
    t_single = close["evaluation"]["eval_total_s"] if close else None
    enc1 = close["evaluation"]["encoder_s"] if close else None
    act1 = close["evaluation"]["action_encoder_s"] if close else None
    pred1 = close["evaluation"]["predictor_s"] if close else None
    rows = []
    Bs = [1, 2, 4, 8, 16, 32]
    for B in Bs:
        # Naive
        if ("naive", B) in measured:
            m = measured[("naive", B)]
            rows.append(["Naive", B, "measured", m["encoder_s"], m["action_s"], m["predictor_s"], m["eval_s"], m["e2e_s"], m["upload"], m["download"], m["n_out"], m["rel_l2"], m["cos"]])
        elif B == 1 and t_single is not None:
            rows.append(["Naive", B, "measured*", enc1, act1, pred1, t_single, None, 60828838, 1051099, 1, close["accuracy_vs_sim"]["rel_l2"], close["accuracy_vs_sim"]["cosine"]])
        elif t_single is not None:
            rows.append(["Naive", B, "derived", None, None, None, B * t_single, B * t_single + 0.67, 60828838 + (B - 1) * 30414419, B * 1051099, B, None, None])
        # Reuse
        if ("reuse", B) in measured:
            m = measured[("reuse", B)]
            rows.append(["Reuse", B, "measured", m["encoder_s"], m["action_s"], m["predictor_s"], m["eval_s"], m["e2e_s"], m["upload"], m["download"], m["n_out"], m["rel_l2"], m["cos"]])
        elif enc1 is not None:
            ev = enc1 + B * (act1 + pred1)
            rows.append(["Reuse", B, "derived", enc1, B * act1, B * pred1, ev, ev + 0.67, 60828838 + (B - 1) * 30414419, B * 1051099, B, None, None])
        # Packed
        if ("packed", B) in measured:
            m = measured[("packed", B)]
            rows.append(["Packed", B, "measured", m["encoder_s"], m["action_s"], m["predictor_s"], m["eval_s"], m["e2e_s"], m["upload"], m["download"], m["n_out"], m["rel_l2"], m["cos"]])
        elif B == 1 and t_single is not None:
            rows.append(["Packed", B, "measured*", enc1, act1, pred1, t_single, None, 60828838, 1051099, 1, close["accuracy_vs_sim"]["rel_l2"], close["accuracy_vs_sim"]["cosine"]])
    headers = ["recipe", "B", "source", "encoder_s", "action_s", "predictor_s", "eval_total_s",
               "e2e_s", "upload_bytes", "download_bytes", "output_cts", "rel_l2", "cosine"]
    with open(os.path.join(TAB, "exp3_ablation.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(headers); w.writerows(rows)
    # speedup table vs Naive / Reuse (derived where needed)
    def eval_of(recipe, B):
        for r in rows:
            if r[0] == recipe and r[1] == B:
                return r[6]
        return None
    sp_rows = []
    for B in Bs:
        n, ru, pa = eval_of("Naive", B), eval_of("Reuse", B), eval_of("Packed", B)
        sp_rows.append([B, n, ru, pa, (n / pa if n and pa else None), (ru / pa if ru and pa else None),
                        "N/A" if n is None or pa is None else "x"])
    write_md(
        os.path.join(TAB, "exp3_ablation.md"), headers, rows,
        "Experiment 3 — Naive / Reuse / Packed ablation over B in {1,2,4,8,16,32}",
        "Measured rows come from real client/server runs (results/raw/exp3); * B=1 single-candidate "
        "reference is the clean OMP_NUM_THREADS=16 run (results/raw/fhe_smoke_clean_omp16.json). "
        "Derived rows use the measured components: Naive(B)=B*T_single, Reuse(B)=T_enc+B*(T_act+T_pred), "
        "E2E = eval + 0.67 s per-request client overhead, upload = 60,828,838 + (B-1)*30,414,419 B, download = B*1,051,099 B; "
        "linearity is validated by the directly measured Naive B=2 and Reuse B=2,4 rows. "
        "Packed is measured directly at every B. Upload: Naive/Reuse send 1 x ct + B action cts; "
        "Packed sends 1 x ct + 1 packed action ct; outputs B vs 1 cts.",
    )
    write_md(
        os.path.join(TAB, "exp3_speedup.md"),
        ["B", "Naive_eval_s", "Reuse_eval_s", "Packed_eval_s", "Naive/Packed", "Reuse/Packed", "note"],
        sp_rows, "Experiment 3 — Latency and speedup (Packed vs Naive/Reuse)",
    )
    # op counts table
    op_rows = []
    if close:
        op_rows.append(["single (measured FHE)", 502, 1424, 40, 26, 1563, 235, 4])
        op_rows.append(["single (simulator)", 502, 1420, 40, 26, 1563, 0, 0])
    for B in Bs:
        if ("packed", B) in measured:
            o = measured[("packed", B)]["ops"]
            op_rows.append([f"packed B={B} (measured FHE)", o.get("rotate"), o.get("mul_pt"), o.get("mul_ct"), o.get("square"), o.get("add"), o.get("rescale"), o.get("level_burn")])
    with open(os.path.join(TAB, "exp3_opcounts.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case", "rotate", "mul_pt", "mul_ct", "square", "add", "rescale", "level_burn"]); w.writerows(op_rows)
    write_md(
        os.path.join(TAB, "exp3_opcounts.md"), ["case", "rotate", "mul_pt", "mul_ct", "square", "add", "rescale", "level_burn"],
        op_rows, "Experiment 3 — Operation counts (FHE measured vs slot simulator)",
    )
    print("wrote exp3 tables:", len(rows), "rows")


def model_tables():
    m = load(os.path.join(ROOT, "runs", "tiny", "metrics.json"))
    le = load(os.path.join(RAW, "lewm_repro.json"))
    if m:
        L = m["latent"]
        rows = []
        for k, name in [
            ("cryptojepa_tiny_pred", "CryptoJEPA-Tiny predictor"),
            ("state_keeping_context_latent", "context-copy baseline (z_t)"),
            ("state_keeping_teacher_latent", "teacher latent copy (frame t)"),
            ("teacher_lewm_predictor", "LeWM predictor (teacher)"),
            ("mean_baseline", "mean latent baseline"),
        ]:
            v = L[k]
            rows.append([name, v["mse"], v["rel_l2"], v["cosine"], v["max_abs"]])
        write_md(os.path.join(TAB, "model_latent.md"), ["method", "MSE", "rel L2", "cosine", "max abs"], rows,
                 "CryptoJEPA-Tiny latent prediction on 3,000 PushT validation windows (64-d unit-RMS target space)")
        S = m["state_probe"]
        rows = []
        for k, name in [
            ("cryptojepa_tiny_pred", "CryptoJEPA-Tiny predictor"),
            ("state_keeping_context_latent", "context-copy baseline"),
            ("state_keeping_teacher_latent", "teacher latent copy"),
            ("teacher_lewm_predictor", "LeWM predictor (teacher)"),
            ("target_latent_oracle", "teacher target latent (oracle)"),
            ("state_keeping_true_state", "true previous state (state-keeping)"),
        ]:
            v = S[k]
            rows.append([name, v["mse"], v["l2"]])
        write_md(os.path.join(TAB, "model_state_probe.md"), ["method", "MSE", "L2 (raw state units)"], rows,
                 "State probe (5-fold-CV ridge latent -> 7-d PushT state), 3,000 validation windows",
                 "Probe fitted on teacher target latents (train split); evaluated on predicted latents.")
    if le:
        rows = [
            ["LeWM predictor vs target", le["metrics"]["pred_vs_target"]["mse"], le["metrics"]["pred_vs_target"]["rel_l2"], le["metrics"]["pred_vs_target"]["cosine"], le["metrics"]["pred_vs_target"]["max_abs"]],
            ["copy current frame", le["metrics"]["state_keeping_copy"]["mse"], le["metrics"]["state_keeping_copy"]["rel_l2"], le["metrics"]["state_keeping_copy"]["cosine"], le["metrics"]["state_keeping_copy"]["max_abs"]],
            ["mean latent", le["metrics"]["mean_latent_baseline"]["mse"], le["metrics"]["mean_latent_baseline"]["rel_l2"], le["metrics"]["mean_latent_baseline"]["cosine"], le["metrics"]["mean_latent_baseline"]["max_abs"]],
        ]
        write_md(os.path.join(TAB, "lewm_repro.md"), ["method", "MSE", "rel L2", "cosine", "max abs"], rows,
                 "Official LeWorldModel reproduction (18,034,478 params) on 128 PushT 224x224 samples",
                 f"Latency {le['latency_ms_per_sample']:.2f} ms/sample (H20, batch {le['batch_size']}). Raw: results/raw/lewm_repro.json.")
    print("wrote model tables")


if __name__ == "__main__":
    exp1_table()
    exp2_table()
    exp3_tables()
    model_tables()
