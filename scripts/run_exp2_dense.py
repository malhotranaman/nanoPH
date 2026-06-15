#!/usr/bin/env python
"""Exp 2 DENSE orchestrator (torch-free driver): per model, dense-finetune -> track -> viz.

    nohup caffeinate -i uv run python scripts/run_exp2_dense.py \
      --configs configs/exp2_tinyllama_dense.yaml configs/exp2_gemma_dense.yaml \
                configs/exp2_phi3_dense.yaml configs/exp2_mistral_dense.yaml \
      > logs/exp2_dense.out 2>&1 &
    disown

Strictly sequential (never two heavy MPS jobs at once). Idempotent: skips finished runs/stages, so a
re-run resumes. Each stage is an isolated subprocess; one model's failure doesn't kill the rest.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path

from phlatent.config import load_exp2  # torch-free

REPO = Path(__file__).resolve().parent.parent
PY = ["uv", "run", "python"]
LOGS = REPO / "logs"
TIMEOUTS = {"finetune": 4 * 3600, "track": 4 * 3600, "viz": 900}


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def hb(logf: Path, msg: str) -> None:
    line = f"[{ts()}] {msg}\n"
    with open(logf, "a") as f:
        f.write(line)
    print(f"{logf.stem}: {line}", end="", flush=True)


def run(argv, logf: Path, timeout: int) -> int:
    with open(logf, "a") as f:
        f.write(f"[{ts()}] $ {' '.join(argv)}\n")
        f.flush()
        try:
            return subprocess.run(argv, cwd=str(REPO), stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            f.write(f"[{ts()}] TIMEOUT after {timeout}s -- child killed\n")
            return -1


def _run_done(cfg, run_label) -> bool:
    return (Path(cfg.checkpoints_dir) / cfg.name / run_label / f"checkpoint-{cfg.train.stop_at}").exists()


def _track_done(cfg) -> bool:
    p = Path(cfg.results_dir) / "summaries" / f"{cfg.name}.parquet"
    if not p.exists():
        return False
    try:
        import pandas as pd
        return set(cfg.runs).issubset(set(pd.read_parquet(p, columns=["run"])["run"].astype(str).unique()))
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", nargs="+", required=True)
    args = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    summary_path = LOGS / "exp2_dense_summary.json"
    summary = {"started": ts(), "models": {}}

    def save():
        summary["updated"] = ts()
        summary_path.write_text(json.dumps(summary, indent=2, default=str))

    for cfg_path in args.configs:
        cfg = load_exp2(cfg_path)
        name = cfg.name
        logf = LOGS / f"{name}.log"
        m = summary["models"][name] = {"config": cfg_path, "stages": {}}
        try:
            # 1. dense fine-tune, per run (idempotent on the final dense checkpoint)
            for r in list(cfg.runs):
                if _run_done(cfg, r):
                    hb(logf, f"SKIP {name}/finetune:{r} (checkpoint-{cfg.train.stop_at} present)")
                    m["stages"][f"finetune:{r}"] = {"status": "skipped"}
                    continue
                hb(logf, f"START {name}/finetune:{r}")
                t0 = time.time()
                rc = run(PY + ["scripts/run_exp2_dense_finetune.py", "--config", cfg_path, "--run", r],
                         logf, TIMEOUTS["finetune"])
                m["stages"][f"finetune:{r}"] = {"status": "ok" if rc == 0 else f"rc_{rc}", "seconds": round(time.time() - t0, 1)}
                save()
                if rc != 0:
                    hb(logf, f"ABORT {name}: finetune {r} rc={rc}; skipping rest of this model")
                    break
            # 2. track (last-token)
            if _track_done(cfg):
                hb(logf, f"SKIP {name}/track (summaries present)")
                m["stages"]["track"] = {"status": "skipped"}
            else:
                hb(logf, f"START {name}/track")
                t0 = time.time()
                rc = run(PY + ["scripts/run_exp2_track.py", "--config", cfg_path], logf, TIMEOUTS["track"])
                m["stages"]["track"] = {"status": "ok" if rc == 0 else f"rc_{rc}", "seconds": round(time.time() - t0, 1)}
            save()
            # 3. informative figures
            hb(logf, f"START {name}/viz")
            t0 = time.time()
            rc = run(PY + ["scripts/run_exp2_dense_viz.py", "--config", cfg_path], logf, TIMEOUTS["viz"])
            m["stages"]["viz"] = {"status": "ok" if rc == 0 else f"rc_{rc}", "seconds": round(time.time() - t0, 1)}
            hb(logf, f"DONE {name}")
        except Exception as e:  # noqa: BLE001 - never let one model kill the rest
            m["fatal"] = f"{type(e).__name__}: {e}"
            with open(logf, "a") as f:
                f.write(f"[{ts()}] FATAL\n{traceback.format_exc()}\n")
        save()

    summary["finished"] = ts()
    save()
    print(f"\n=== dense pipeline done -> {summary_path} ===")


if __name__ == "__main__":
    main()
