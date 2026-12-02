"""Freeze and run the leaf-side cap-placement replication (no COCO/held-out data)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch
import budget_runtime as rt

ROLES = ("V_SOURCE", "V_SHIFT")
SHARED_FILES = {name: rt.SHARED / filename for name, filename in (
    ("inventory", "pilot_inventory.csv"), ("instances", "pilot_instances.jsonl"),
    ("readiness", "pilot_readiness.json"))}
SOURCE_FILES = [Path(__file__).resolve(), Path(rt.__file__).resolve(), Path(rt.jp.__file__).resolve(),
                rt.ROOT / "src/mva_pilot.py", rt.ROOT / "src/mva_model.py"]
SEED = 20261126
CAPS = (10, 16, 20, 30, 50)
THRESHOLDS = (.001, .005, .01, .02, .03, .05, .075, .1, .15, .2, .3, .4, .5, .65, .8, .9, .95)


def sha(path):
    return rt.jp.file_sha256(path)


def dump(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != data:
            raise RuntimeError(f"Refusing to overwrite different data: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x", encoding="utf-8") as f:
        f.write(text)
    os.replace(temporary, path)


def input_rows():
    rows = []
    with SHARED_FILES["inventory"].open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["split_role"] not in ROLES or r["mask_status"].lower() != "valid":
                continue
            row = {**r, "height": int(r["height"]), "width": int(r["width"])}
            rows.append(row)
    rows = rt.jp.select_dev(rows)
    if len(rows) != 2947 or len({r["image_id"] for r in rows}) != 2947:
        raise ValueError("Expected the frozen 2,947 unique development requests")
    ready = json.loads(SHARED_FILES["readiness"].read_text(encoding="utf-8"))
    plant_roles = defaultdict(set)
    for r in rows:
        plant_roles[r["biological_plant_id"]].add(r["split_role"])
    if any(len(roles) != 1 for roles in plant_roles.values()):
        raise ValueError("A biological plant crosses development roles")
    for role in ROLES:
        selected = [r for r in rows if r["split_role"] == role]
        expected = ready["counts_by_role"][role]
        if len(selected) != expected["frames"] or len({r["biological_plant_id"] for r in selected}) != expected["plant_units"]:
            raise ValueError("Not the frozen development split")
    return rows


def timing_ids(rows, n):
    plants = defaultdict(list)
    for r in rows:
        plants[(r["split_role"], r["genotype"], r["biological_plant_id"])].append(r)
    ordered_by_plant = sorted(plants)
    rng = random.Random(SEED + n)
    # Equal allocation per plant, remainder fixed before opening predictions.
    if n < len(plants):
        raise ValueError("Timing stream must cover all development plants")
    remainders = set(rng.sample(ordered_by_plant, n % len(plants)))
    ids = []
    for key in ordered_by_plant:
        group = plants[key]
        want = n // len(plants) + (key in remainders)
        if len(group) < want:
            raise ValueError("Cannot get planned coverage")
        ids.extend(group[i]["image_id"] for i in np.linspace(0, len(group)-1, want, dtype=int))
    if len(set(ids)) != n:
        raise ValueError("Duplicate development request in timing stream")
    rng.shuffle(ids)
    return ids


def plan_digest():
    """Digest of the frozen study plan, or null when the plan is not redistributed.

    A run from this package finds no plan file and records null, while every other
    field of the manifest pins an input the package does carry.
    """
    plans = sorted(Path(__file__).parent.glob("*_study_plan.txt"))
    return sha(plans[0]) if plans else None


def freeze(out):
    rows = input_rows()
    ready = json.loads(SHARED_FILES["readiness"].read_text(encoding="utf-8"))
    for field in ("inventory", "instances"):
        if sha(SHARED_FILES[field]) != ready[f"pilot_{field}_sha256"]:
            raise ValueError(f"Original pinned {field} changed")
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"protocol": "computing-leaf-matched-caps-v1", "seed": SEED, "scale": 640, "fp32": True,
                "device_threads": 4, "model_steps": {"leaf1000": 1000, "leaf500": 500},
                "versions": rt.jp.versions(), "source_sha256": {p.as_posix(): sha(p) for p in SOURCE_FILES},
                "plan_sha256": plan_digest(),
                "inputs": {k: sha(p) for k, p in SHARED_FILES.items()},
                "weights": {model: sha(rt.weights_path(model)) for model in ("leaf1000", "leaf500")},
                "roles": list(ROLES), "quality_ids": [r["image_id"] for r in rows],
                "timing_ids": {str(n): timing_ids(rows, n) for n in (128, 256)},
                "caps": list(CAPS), "main_cap": 20,
                "score_grid": list(THRESHOLDS), "threshold_calibration_role": "V_SOURCE",
                "timing_sessions": 5, "warmup_per_arm": 50, "shared_device": True}
    dump(out / "manifest.json", manifest)
    print(json.dumps({"manifest": str(out / "manifest.json"), "frames": len(rows),
                      "coverage_plants": len({r['biological_plant_id'] for r in rows})}), flush=True)


def check_frozen(out):
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if any(sha(p) != manifest["source_sha256"][p.as_posix()] for p in SOURCE_FILES):
        raise ValueError("Source changed after freeze; do not mix versions")
    if any(sha(p) != manifest["inputs"][k] for k, p in SHARED_FILES.items()):
        raise ValueError("Original data manifest changed")
    if rt.jp.versions() != manifest["versions"]:
        raise ValueError("Versions changed after freeze")
    rows = input_rows()
    if [r["image_id"] for r in rows] != manifest["quality_ids"]:
        raise ValueError("Quality stream changed after freeze")
    return manifest, {r["image_id"]: r for r in rows}


def smi():
    cmd = ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]
    p = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", check=True)
    return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]


def guard_cuda_processes(allowed_pids):
    """Refuse peer compute contexts unless previously verified stale and explicitly listed."""
    unexpected = []
    for line in smi():
        parts = line.split(",", 1)
        if len(parts) != 2:
            continue
        text = parts[1].lower()
        if any(name in text for name in ("python", "torchrun", "wsl", "ollama", "cuda")):
            pid = int(parts[0].strip())
            if pid not in {os.getpid(), *allowed_pids}:
                unexpected.append(line)
    if unexpected:
        raise RuntimeError(f"Uncleared compute contexts; no timing started: {unexpected}")


def infer_arm(spec):
    if spec.startswith("early"):
        k = int(spec[5:])
        if k not in CAPS:
            raise ValueError("Cap not frozen")
        return rt.Arm("early", k)
    if spec == "late20":
        return rt.Arm("late", 20)
    if spec in {"ref", "dynamic"}:
        return rt.Arm(spec)
    raise ValueError("Invalid arm")


def threshold_file(out, model):
    return out / f"{model}_score_threshold.json"


def calibrate(out, model):
    manifest, rows = check_frozen(out)
    raw = out / f"{model}_ref_quality.jsonl"
    complete = json.loads(raw.with_suffix(".done.json").read_text(encoding="utf-8"))
    if complete["sha256"] != sha(raw):
        raise ValueError("Reference stream differs from completion record")
    ids = set(manifest["quality_ids"])
    scores = []
    with raw.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            iid = r["image_id"]
            ids.remove(iid)
            if rows[iid]["split_role"] == "V_SOURCE":
                scores.append([p["score"] for p in r["instances"]])
    if ids or len(scores) != 1737:
        raise ValueError("Reference stream closed with calibration rows missing")
    target = float(np.mean([min(20, len(x)) for x in scores]))
    grid = [(t, float(np.mean([sum(s >= t for s in x) for x in scores]))) for t in THRESHOLDS]
    chosen, mean = min(grid, key=lambda p: (abs(p[1]-target), p[0]))
    dump(threshold_file(out, model), {"threshold": chosen, "target_mean_masked": target,
                                    "matched_mean_masked": mean, "delta": mean-target,
                                    "calibration_role": "V_SOURCE", "reference_sha256": complete["sha256"],
                                    "grid": [{"threshold": t, "mean_masked": x} for t, x in grid]})


def resolve_arm(out, model, spec):
    if spec != "score":
        return infer_arm(spec)
    note = json.loads(threshold_file(out, model).read_text(encoding="utf-8"))
    if note["threshold"] not in THRESHOLDS or note["calibration_role"] != "V_SOURCE":
        raise ValueError("Score threshold was not pre-calibrated from the frozen grid")
    return rt.Arm("score", threshold=note["threshold"])


def save_stream(dest, iterator, record):
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        n = 0
        for row in iterator:
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            n += 1
            if n % 100 == 0:
                f.flush()
                print(f"{dest.name}: {n}", flush=True)
    dump(dest.with_suffix(".done.json"), {**record, "n": n, "sha256": sha(dest)})


def summarize_rows(rows):
    t = [r["service_ms"] for r in rows]
    return {"requests": len(rows), "mean_ms": float(np.mean(t)), "p95_ms": float(np.percentile(t, 95)),
            "mean_candidates": float(np.mean([r["candidates"] for r in rows])),
            "mean_masked": float(np.mean([r["masked"] for r in rows])),
            "mean_delivered": float(np.mean([r["delivered"] for r in rows])),
            "binding_fraction": float(np.mean([r["candidates"] > r["cap"] for r in rows])),
            "stage_mean_ms": {key: float(np.mean([r[key] for r in rows])) for key in
                              ("decode_ms", "resize_transfer_ms", "forward_ms", "restore_ms", "encode_serialize_ms")}}


def probe(device):
    # Small deterministic GEMM. Probe is outside the request clock and used only to flag sessions.
    rng = torch.Generator(device="cpu").manual_seed(812)
    a = torch.randn((768, 768), generator=rng).to(device)
    b = torch.randn((768, 768), generator=rng).to(device)
    for _ in range(2):
        _ = a @ b
    rt.jp.sync(device)
    import time
    overhead_start = time.perf_counter()
    for _ in range(8):
        _ = a @ b
    rt.jp.sync(device)
    return (time.perf_counter() - overhead_start) * 1000 / 8


def run(args):
    out = args.out
    manifest, by_id = check_frozen(out)
    device = torch.device(args.device)
    if device.type == "cuda":
        guard_cuda_processes(args.allow_stale_cuda_pid)
    rt.jp.seed_backend(43, device)
    torch.set_num_threads(manifest["device_threads"])
    model, digest = rt.build_model(args.model, device, expected_sha256=manifest["weights"][args.model])
    identity = {"device": str(device), "platform_processor": platform.processor(), "model": args.model,
                "weight_sha256": digest, "manifest_sha256": sha(out / "manifest.json"),
                "cuda_contexts_begin": smi() if device.type == "cuda" else [], "pid": os.getpid()}

    def request(hook, iid, blob):
        row = by_id[iid]
        return rt.measure_request(model, hook, iid, blob, device, (row["height"], row["width"]), leaf=True)

    if args.phase == "quality":
        spec, ids = args.arm, manifest["quality_ids"]
        if device.type != "cuda":
            raise ValueError("CPU is only a timing bridge, not an additional quality suite")
        def iterator():
            with rt.service_arm(model, resolve_arm(out, args.model, spec)) as hook:
                for iid in ids:
                    result, _ = request(hook, iid, rt.jp.input_bytes(by_id[iid]))
                    yield result
        save_stream(out / f"{args.model}_{spec}_quality.jsonl", iterator(), {**identity, "arm": spec, "diagnostic_only": False})
        return

    ids = manifest["timing_ids"][str(args.frames)]
    if args.phase == "smoke":
        ids = ids[:args.smoke_frames]
        blobs = {iid: rt.jp.input_bytes(by_id[iid]) for iid in ids}
        fetched = {}
        for name in ("ref", "early20", "late20"):
            with rt.service_arm(model, resolve_arm(out, args.model, name)) as hook:
                fetched[name] = [request(hook, iid, blobs[iid])[0] for iid in ids]
        checks = []
        for ref, early, late in zip(*(fetched[x] for x in ("ref", "early20", "late20"))):
            li, ei = late["instances"], early["instances"]
            n = ref["candidates"]
            assert n == early["candidates"] == late["candidates"] == ref["masked"] == late["masked"]
            assert early["masked"] == min(20, n) == len(li) == len(ei)
            assert li == ref["instances"][:20]
            assert all({k: v for k, v in a.items() if k != "segmentation"} ==
                       {k: v for k, v in b.items() if k != "segmentation"} for a, b in zip(ei, li))
            checks.append({"image_id": ref["image_id"], "candidates": n,
                           "early_masked": early["masked"], "late_masked": late["masked"],
                           "different_mask_RLE": sum(a["segmentation"] != b["segmentation"] for a, b in zip(ei, li))})
        if not any(c["candidates"] > 20 for c in checks):
            raise RuntimeError("Smoke lacks a binding request")
        result = {**identity, "diagnostic_only": True, "checks": checks}
        dest = out / f"{args.model}_{args.device}_smoke.json"
        dump(dest, result)
        print(json.dumps(result, ensure_ascii=True), flush=True)
        return

    last_smoke = json.loads((out / f"{args.model}_{args.device}_smoke.json").read_text(encoding="utf-8"))
    if last_smoke["manifest_sha256"] != identity["manifest_sha256"]:
        raise ValueError("Run a matching smoke before timing")
    # A0 CPU and matched CUDA bridge use exactly the same 3 arms. Additional arms can be
    # measured separately when comparing strategies rather than hardware.
    names = ["ref", "early20", "late20"] if args.hardware_bridge else ["ref", "early20", "late20", "score", "early16", "dynamic"]
    if args.device == "cpu" and (args.model != "leaf1000" or not args.hardware_bridge):
        raise ValueError("CPU only eligible for the A0 matched-hardware bridge")
    order = names[(args.session-1) % len(names):] + names[:(args.session-1) % len(names)]
    blobs = {iid: rt.jp.input_bytes(by_id[iid]) for iid in ids}
    rows, baselines, warmup, before = {}, {}, {}, probe(device)
    prefix = f"{args.model}_{args.device}_{'bridge' if args.hardware_bridge else 'strategy'}_{args.frames}_session{args.session}"
    if (out / f"{prefix}.json").exists():
        raise FileExistsError("Session already complete")
    for name in order:
        if device.type == "cuda":
            guard_cuda_processes(args.allow_stale_cuda_pid)
        baselines[name] = probe(device)
        with rt.service_arm(model, resolve_arm(out, args.model, name)) as hook:
            warmup[name] = [request(hook, iid, blobs[iid])[1]["service_ms"]
                            for iid in (ids[i % len(ids)] for i in range(manifest["warmup_per_arm"]))]
            rows[name] = [request(hook, iid, blobs[iid])[1] for iid in ids]
        save_stream(out / f"{prefix}_{name}.jsonl", rows[name], {**identity, "arm": name, "session": args.session,
                    "diagnostic_only": False})
    after = probe(device)
    ratio = {k: v/before for k, v in {**baselines, "end": after}.items()}
    report = {**identity, "session": args.session, "n_frames": len(ids), "arm_order": order,
              "probe_ms": {"start": before, **baselines, "end": after}, "probe_ratios": ratio,
              "interference_flag": any(not .85 <= r <= 1.15 for r in ratio.values()),
              "warmup_ms": warmup, "configurations": {k: summarize_rows(v) for k, v in rows.items()},
              "cuda_contexts_end": smi() if device.type == "cuda" else []}
    dump(out / f"{prefix}.json", report)
    print(json.dumps({"completed": prefix, "flagged": report["interference_flag"], "frames": len(ids)}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "smoke", "quality", "calibrate", "timing"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--model", choices=("leaf1000", "leaf500"), default="leaf1000")
    p.add_argument("--arm", default="ref", choices=("ref", "late20", "score", "dynamic", *(f"early{k}" for k in CAPS)))
    p.add_argument("--frames", type=int, choices=(128, 256), default=256)
    p.add_argument("--session", type=int, choices=range(1, 6), default=1)
    p.add_argument("--smoke-frames", type=int, choices=range(2, 17), default=4)
    p.add_argument("--hardware-bridge", action="store_true")
    p.add_argument("--allow-stale-cuda-pid", action="append", type=int, default=[])
    args = p.parse_args()
    if args.phase == "freeze":
        freeze(args.out)
    elif args.phase == "calibrate":
        calibrate(args.out, args.model)
    else:
        run(args)


if __name__ == "__main__":
    main()
