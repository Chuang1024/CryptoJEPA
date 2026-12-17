"""One-command reproduction of the independent next-action control experiment.

Usage (from CryptoJEPA/, in the experiment environment; see README):
    python experiments/action_dependence/run_all.py --config experiments/action_dependence/configs/formal.json

Steps:
  1. verify frozen artifacts (checkpoint / config / stats / LeWM / export / target pipeline)
  2. collect the independent PushT test set if data/action_dependence/<name>_raw is absent
  3. run the paired true-vs-donor action control (targets, A/B, context copy, bootstrap)
  4. compute exploratory robustness summaries

Raw test data are written under data/action_dependence/<name>_raw/ (gitignored; raw PushT
frames are never committed). Scripts, config, manifests, per-episode/per-window metrics,
summaries and logs are committed under experiments/action_dependence/<name>/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def run(cmd, log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("+", " ".join(str(c) for c in cmd), flush=True)
    with open(log_path, "a") as log:
        log.write("+ " + " ".join(str(c) for c in cmd) + "\n")
        log.flush()
        p = subprocess.run([str(c) for c in cmd], cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        raise SystemExit(f"command failed ({p.returncode}); see {log_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--raw-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--skip-collect", action="store_true")
    ap.add_argument("--no-teacher-baseline", action="store_true")
    ap.add_argument("--stablewm-path", default=None,
                    help="path to stable-worldmodel checkout (default: STABLEWM_PATH or D:\\DSH\\JEPA\\stable-worldmodel)")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    name = cfg.get("name", "run")
    raw_dir = Path(args.raw_dir) if args.raw_dir else ROOT / "data" / "action_dependence" / f"{name}_raw"
    out_dir = Path(args.out_dir) if args.out_dir else HERE / name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run_all.log"
    if log_path.exists():
        log_path.unlink()
    py = sys.executable
    if not args.skip_verify:
        run([py, HERE / "verify_artifacts.py"], log_path)
    if not args.skip_collect and not (raw_dir / "raw_test.npz").exists():
        collect_cmd = [py, HERE / "collect_test_set.py", "--config", args.config, "--out-dir", raw_dir]
        if args.stablewm_path:
            collect_cmd += ["--stablewm-path", args.stablewm_path]
        run(collect_cmd, log_path)
    cmd = [py, HERE / "run_action_control.py", "--config", args.config,
           "--raw-dir", raw_dir, "--out-dir", out_dir]
    if not args.no_teacher_baseline:
        cmd.append("--teacher-baseline")
    run(cmd, log_path)
    run([py, HERE / "robustness.py", "--dir", out_dir], log_path)
    print(f"done: {out_dir}")


if __name__ == "__main__":
    main()
