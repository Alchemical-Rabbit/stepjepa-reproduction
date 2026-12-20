"""Memory-gated concurrent job runner.

Runs tasks from a JSON list with up to --concurrency jobs in flight, waiting for
free GPU memory before starting each so several runs share one GPU without OOM.

Task: {"run_name": str, "preset": str, "set": {"dotted.key": value, ...}}
Usage: python scripts/runner.py tasks/all.json --concurrency 3 --need-mb 8000
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_LOCK = threading.Lock()


def free_mb() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    return int(out)


def n_train_procs() -> int:
    # match the interpreter + module, not any shell whose command line merely
    # mentions the module name (pgrep -f self-matches otherwise)
    out = subprocess.run(["pgrep", "-fc", r"venv/bin/python -m stepjepa\.train"],
                         capture_output=True, text=True)
    try:
        return int(out.stdout.strip() or 0)
    except ValueError:
        return 0


def run_task(t, need_mb, poll, max_procs):
    name = t["run_name"]
    if (ROOT / "runs" / name / "summary.json").exists():
        print(f"[skip] {name} already complete", flush=True)
        return
    cmd = [str(ROOT / ".venv/bin/python"), "-m", "stepjepa.train",
           "--preset", t.get("preset", "prontoqa"), "--run-name", name]
    sets = [f"{k}={v}" for k, v in t.get("set", {}).items()]
    if sets:
        cmd += ["--set"] + sets
    env = dict(os.environ)
    env["PYTHONPATH"] = "src"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    while True:
        with _LOCK:
            if free_mb() >= need_mb and n_train_procs() < max_procs:
                print(f"[start] {name} :: {' '.join(sets)}", flush=True)
                break
        time.sleep(poll)
    with open(ROOT / "logs" / f"{name}.log", "w") as lf:
        subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env)
    print(f"[done]  {name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--need-mb", type=int, default=8000)
    ap.add_argument("--poll", type=int, default=45)
    ap.add_argument("--max-procs", type=int, default=3)
    args = ap.parse_args()
    tasks = json.loads(Path(args.tasks).read_text())
    (ROOT / "logs").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        list(ex.map(lambda t: run_task(t, args.need_mb, args.poll, args.max_procs), tasks))
    print("RUNNER_DONE", flush=True)


if __name__ == "__main__":
    main()
