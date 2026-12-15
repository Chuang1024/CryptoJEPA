"""Orchestrate client/server FHE experiment suites on the compute host.

Launches one server process and one client process per shard (separate OS
processes, TCP over loopback, serialized ciphertexts).  Jobs are assigned to shards
with longest-processing-time-first scheduling.

Suites
------
correctness : N held-out samples, single-candidate end-to-end FHE inference
perf        : clean single-candidate timing run (+ packed B=32)
ablation    : Naive / Reuse / Packed for B in {1,2,4,8,16,32} on one context with
              B candidate actions

Usage (compute host):
    python benchmarks/run_suite.py --suite correctness --nshards 4 --samples 16 \
        --keydir /root/fhe_keys/tiny_fixed --server-keys /root/fhe_keys/tiny_fixed_server \
        --weights runs/tiny/fhe_weights.npz --data-eval data/fhe_eval_samples.npz \
        --data-ablation data/fhe_ablation.npz --outdir results/raw/exp1
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def job_cost(j):
    r, B = j["recipe"], j["B"]
    if r == "single":
        return 135.0
    if r == "packed":
        return 135.0
    if r == "reuse":
        return 85.0 + 50.0 * B
    if r == "naive":
        return 135.0 * B
    return 100.0


def assign_lpt(jobs, nshards):
    shards = [[] for _ in range(nshards)]
    loads = [0.0] * nshards
    for j in sorted(jobs, key=lambda x: -job_cost(x)):
        i = min(range(nshards), key=lambda k: loads[k])
        shards[i].append(j)
        loads[i] += job_cost(j)
    return shards, loads


def build_jobs(args):
    if args.suite == "correctness":
        return [{"dataset": "eval", "recipe": "single", "B": 1, "sample": i}
                for i in range(args.samples)]
    if args.suite == "perf":
        return [{"dataset": "eval", "recipe": "single", "B": 1, "sample": 0}]
    if args.suite == "ablation":
        js = []
        for B in args.bs:
            for recipe in ["naive", "reuse", "packed"]:
                js.append({"dataset": "ablation", "recipe": recipe, "B": B, "sample": 0})
        return js
    raise ValueError(args.suite)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["correctness", "perf", "ablation"], required=True)
    ap.add_argument("--keydir", required=True)
    ap.add_argument("--server-keys", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-eval", default="data/fhe_eval_samples.npz")
    ap.add_argument("--data-ablation", default="data/fhe_ablation.npz")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--nshards", type=int, default=4)
    ap.add_argument("--omp-threads", type=int, default=0)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--bs", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--port-base", type=int, default=9700)
    ap.add_argument("--max-server-requests", type=int, default=0)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--jobs-json", default=None,
                    help="explicit job list (JSON file), overrides --suite job generation")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    jobs = json.load(open(args.jobs_json)) if args.jobs_json else build_jobs(args)
    nshards = max(1, min(args.nshards, len(jobs)))
    shards, loads = assign_lpt(jobs, nshards)
    omp = args.omp_threads if args.omp_threads > 0 else max(1, 128 // nshards)
    print(f"[suite] {args.suite}: {len(jobs)} jobs on {nshards} shards, OMP_NUM_THREADS={omp}")
    for i, s in enumerate(shards):
        print(f"  shard {i}: cost~{loads[i]:.0f}s jobs={[(j['recipe'], j['B'], j.get('sample')) for j in s]}")

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(omp)
    procs = []
    for i, shard_jobs in enumerate(shards):
        if not shard_jobs:
            continue
        sd = os.path.join(args.outdir, f"shard{i}")
        os.makedirs(sd, exist_ok=True)
        jobfile = os.path.join(sd, "jobs.json")
        with open(jobfile, "w") as f:
            json.dump(shard_jobs, f)
        port = args.port_base + i
        slog = os.path.join(sd, "server.log")
        clog = os.path.join(sd, "client.jsonl")
        srv = subprocess.Popen(
            [args.python, os.path.join(ROOT, "src", "server", "server.py"),
             "--server-keys", args.server_keys, "--weights", args.weights,
             "--port", str(port), "--out", os.path.join(sd, "server.jsonl"),
             "--max-requests", str(args.max_server_requests)],
            env=env, stdout=open(slog, "w"), stderr=subprocess.STDOUT,
        )
        procs.append({"shard": i, "port": port, "srv": srv, "sd": sd, "slog": slog,
                      "jobfile": jobfile, "clog": clog, "client": None})
    # wait for servers
    t0 = time.time()
    for p in procs:
        ready = False
        while time.time() - t0 < 600:
            if os.path.exists(p["slog"]):
                txt = open(p["slog"], errors="replace").read()
                if "SERVER_READY" in txt:
                    ready = True
                    break
                if p["srv"].poll() is not None:
                    break
            time.sleep(1.0)
        if not ready:
            print(f"[suite] server shard {p['shard']} failed to start; log:\n"
                  + open(p["slog"], errors="replace").read()[-2000:])
            raise SystemExit(1)
        print(f"[suite] server shard {p['shard']} ready on port {p['port']} ({time.time()-t0:.0f}s)", flush=True)
    # launch clients
    for p in procs:
        p["client"] = subprocess.Popen(
            [args.python, os.path.join(ROOT, "src", "client", "client.py"), "run",
             "--keydir", args.keydir, "--data-eval", args.data_eval,
             "--data-ablation", args.data_ablation, "--jobs", p["jobfile"],
             "--port", str(p["port"]), "--out", p["clog"], "--shard", "0", "--nshards", "1"],
            env=env, stdout=open(os.path.join(p["sd"], "client.log"), "w"),
            stderr=subprocess.STDOUT,
        )
    # wait for clients
    for p in procs:
        rc = p["client"].wait()
        print(f"[suite] client shard {p['shard']} done rc={rc}", flush=True)
    for p in procs:
        try:
            p["srv"].send_signal(signal.SIGTERM)
        except Exception:
            pass
    for p in procs:
        try:
            p["srv"].wait(timeout=30)
        except Exception:
            p["srv"].kill()

    # merge results
    jobs_out = []
    for p in procs:
        if os.path.exists(p["clog"]):
            for line in open(p["clog"]):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("event") == "job":
                    jobs_out.append(r)
    key = lambda r: (r["recipe"] if "recipe" in r else "", r["B"])
    jobs_out.sort(key=key)
    summary = {
        "suite": args.suite, "nshards": nshards, "omp_threads": omp,
        "weights": args.weights, "keydir": args.keydir,
        "jobs": jobs_out,
        "total_wall_s": time.time() - t0,
    }
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[suite] merged {len(jobs_out)} jobs -> {os.path.join(args.outdir, 'summary.json')} "
          f"(wall {summary['total_wall_s']:.0f}s)")
    for r in jobs_out:
        sv = r["server"]["timings"] or {}
        print(f"  {r['recipe']:8s} B={r['B']:2d} ds={r['dataset']:8s} s={r['sample']:2d} "
              f"e2e={r['client']['e2e_s']:7.1f}s eval={sv.get('eval_total_s', -1):7.1f}s "
              f"enc={sv.get('encoder_s', -1):6.1f} act={sv.get('action_s', -1):6.1f} "
              f"pred={sv.get('predictor_s', -1):6.1f} relL2={r['accuracy_vs_plaintext']['rel_l2']:.2e} "
              f"cos={r['accuracy_vs_plaintext']['cosine']:.6f}")


if __name__ == "__main__":
    main()
