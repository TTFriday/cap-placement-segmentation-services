"""Run A0/A1 quality-only jobs sequentially, with durable child logs."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ARMS = ("ref", "early20", "late20", "score", "early30", "early16", "dynamic")
MODELS = ("leaf1000", "leaf500")


def hashfile(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_status(path, **payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"updated": utc(), "pid": os.getpid(), **payload}, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    manifest = out / "manifest.json"
    manifest_sha = hashfile(manifest)
    status = out / "gpu_quality_queue_status.json"
    with (out / "gpu_quality_queue_started.json").open("x", encoding="utf-8") as f:
        json.dump({"start": utc(), "pid": os.getpid(), "manifest_sha256": manifest_sha,
                   "launcher_sha256": hashfile(Path(__file__)), "models": MODELS, "arms": ARMS,
                   "no_timing_claim": True}, f, indent=2)
    completed = []
    todo = []
    for model in MODELS:
        todo.append((model, "smoke", "ref", out / f"{model}_cuda_smoke.json"))
        for arm in ARMS:
            if arm == "score":
                todo.append((model, "calibrate", "ref", out / f"{model}_score_threshold.json"))
            todo.append((model, "quality", arm, out / f"{model}_{arm}_quality.done.json"))
    try:
        for model, phase, arm, marker in todo:
            label = f"{model}_{phase}_{arm}"
            if marker.exists():
                record = json.loads(marker.read_text(encoding="utf-8"))
                if phase != "calibrate" and record["manifest_sha256"] != manifest_sha:
                    raise ValueError(f"Stale completion marker {marker.name}")
                if phase == "quality" and (record["n"] != 2947 or record["sha256"] != hashfile(out / f"{model}_{arm}_quality.jsonl")):
                    raise ValueError(f"Invalid quality stream {marker.name}")
                completed.append(label)
                continue
            cmd = [sys.executable, "-B", "-u", str(HERE / "run_leaf_budgets.py"), phase,
                   "--out", str(out), "--device", "cuda", "--model", model, "--arm", arm]
            env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
            with (out / f"{label}.log").open("x", encoding="utf-8") as log:
                log.write(json.dumps(cmd) + "\n")
                log.flush()
                with subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
                    write_status(status, stage="running", current=label, child_pid=child.pid, completed=completed)
                    exit_code = child.wait()
            if exit_code or not marker.exists():
                raise RuntimeError(f"{label} did not close a complete result (exit {exit_code})")
            completed.append(label)
        write_status(status, stage="complete", completed=completed, total=len(todo), next="independent quality verification")
    except BaseException as exc:
        write_status(status, stage="failed", current=label, completed=completed, error=str(exc))
        raise


if __name__ == "__main__":
    main()
